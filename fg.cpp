// Generacion de fotogramas x3 experimental para Bedrock (arm64, GLES 3).
// NO probado en dispositivo.
#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <android/log.h>
#include <dlfcn.h>
#include <elf.h>
#include <link.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cstring>
#include <thread>

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "FG3", __VA_ARGS__)
constexpr int MULT = 3;   // 2 = x2

static const char* VS = R"(#version 300 es
out vec2 uv;
void main(){
  vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2);
  uv = p; gl_Position = vec4(p*2.0-1.0, 0.0, 1.0);
})";

// Movimiento por bloques: donde estaba en 'a' lo que ahora esta en 'b'
static const char* FLOW = R"(#version 300 es
precision highp float;
in vec2 uv; out vec4 o;
uniform sampler2D a, b; uniform vec2 px;
float lum(sampler2D s, vec2 p){ return dot(textureLod(s,p,2.0).rgb, vec3(.3,.6,.1)); }
void main(){
  vec2 best = vec2(0.0); float bc = 1e9;
  for(int y=-4;y<=4;y++) for(int x=-4;x<=4;x++){
    vec2 v = vec2(x,y)*8.0; float c = length(v)*0.0005;
    for(int j=-1;j<=1;j++) for(int i=-1;i<=1;i++){
      vec2 q = uv + vec2(i,j)*6.0*px;
      c += abs(lum(b,q) - lum(a,q+v*px));
    }
    if(c<bc){ bc=c; best=v; }
  }
  o = vec4(best/64.0 + 0.5, 0.0, 1.0);
})";

static const char* WARP = R"(#version 300 es
precision highp float;
in vec2 uv; out vec4 o;
uniform sampler2D a, b, f; uniform vec2 px; uniform float t;
void main(){
  vec2 v = (texture(f,uv).rg - 128.0/255.0)*64.0*px;
  vec4 p = textureLod(a, uv + v*t, 0.0);
  vec4 c = textureLod(b, uv - v*(1.0-t), 0.0);
  float bad = smoothstep(0.15, 0.4, distance(p.rgb, c.rgb));
  o = mix(mix(p,c,t), textureLod(b,uv,0.0), bad);
})";

static GLuint tex[3], fbo[3], flowProg, warpProg, vao;   // 0,1 = cuadros; 2 = flujo
static EGLContext ctx = EGL_NO_CONTEXT;
static EGLint W, H;
static int cur;
static bool havePrev, dead;

static GLuint compile(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr); glCompileShader(s);
    GLint ok; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) { char l[512]; glGetShaderInfoLog(s, 512, nullptr, l); LOG("shader: %s", l); dead = true; }
    return s;
}
static GLuint program(const char* fs) {
    GLuint p = glCreateProgram();
    glAttachShader(p, compile(GL_VERTEX_SHADER, VS));
    glAttachShader(p, compile(GL_FRAGMENT_SHADER, fs));
    glLinkProgram(p);
    GLint ok; glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) dead = true;
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "a"), 0);
    glUniform1i(glGetUniformLocation(p, "b"), 1);
    glUniform1i(glGetUniformLocation(p, "f"), 2);
    return p;
}
static void init() {
    glGenTextures(3, tex); glGenFramebuffers(3, fbo); glGenVertexArrays(1, &vao);
    for (int i = 0; i < 3; i++) {
        int w = i < 2 ? W : std::max(1, W / 16), h = i < 2 ? H : std::max(1, H / 16);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexStorage2D(GL_TEXTURE_2D, i < 2 ? 3 : 1, GL_RGBA8, w, h);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, i < 2 ? GL_LINEAR_MIPMAP_NEAREST : GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[i], 0);
    }
    flowProg = program(FLOW); warpProg = program(WARP);
    havePrev = false;
}

struct State {   // guarda y restaura lo que tocamos
    GLint prog, va, rf, df, unit, t[3], s[3], vp[4];
    GLboolean mask[4];
    static constexpr GLenum caps[7] = {GL_BLEND, GL_DEPTH_TEST, GL_SCISSOR_TEST, GL_CULL_FACE,
        GL_STENCIL_TEST, GL_DITHER, GL_RASTERIZER_DISCARD};
    GLboolean on[7];
    State() {
        glGetIntegerv(GL_CURRENT_PROGRAM, &prog); glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &va);
        glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &rf); glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &df);
        glGetIntegerv(GL_ACTIVE_TEXTURE, &unit); glGetIntegerv(GL_VIEWPORT, vp);
        glGetBooleanv(GL_COLOR_WRITEMASK, mask);
        for (int i = 0; i < 3; i++) {
            glActiveTexture(GL_TEXTURE0 + i);
            glGetIntegerv(GL_TEXTURE_BINDING_2D, &t[i]); glGetIntegerv(GL_SAMPLER_BINDING, &s[i]);
            glBindSampler(i, 0);
        }
        for (int i = 0; i < 7; i++) { on[i] = glIsEnabled(caps[i]); glDisable(caps[i]); }
        glColorMask(1, 1, 1, 1);
    }
    ~State() {
        glUseProgram(prog); glBindVertexArray(va);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, rf); glBindFramebuffer(GL_DRAW_FRAMEBUFFER, df);
        for (int i = 0; i < 3; i++) {
            glActiveTexture(GL_TEXTURE0 + i); glBindTexture(GL_TEXTURE_2D, t[i]); glBindSampler(i, s[i]);
        }
        glActiveTexture(unit); glViewport(vp[0], vp[1], vp[2], vp[3]);
        glColorMask(mask[0], mask[1], mask[2], mask[3]);
        for (int i = 0; i < 7; i++) if (on[i]) glEnable(caps[i]);
    }
};

static void bindTex(int prev, int now) {
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, tex[prev]);
    glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, tex[now]);
}

static EGLBoolean hooked(EGLDisplay d, EGLSurface s) {
    EGLContext c = eglGetCurrentContext();
    EGLint w = 0, h = 0, ver = 0;
    eglQuerySurface(d, s, EGL_WIDTH, &w); eglQuerySurface(d, s, EGL_HEIGHT, &h);
    eglQueryContext(d, c, EGL_CONTEXT_CLIENT_VERSION, &ver);
    if (dead || c == EGL_NO_CONTEXT || ver < 3 || w < 64 || h < 64) return eglSwapBuffers(d, s);

    State st;
    if (c != ctx || w != W || h != H) {
        if (c == ctx) { glDeleteTextures(3, tex); glDeleteFramebuffers(3, fbo);
            glDeleteVertexArrays(1, &vao); glDeleteProgram(flowProg); glDeleteProgram(warpProg); }
        ctx = c; W = w; H = h; init();
        if (dead) return eglSwapBuffers(d, s);
    }
    int prev = cur; cur ^= 1;
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0); glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo[cur]);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, tex[cur]); glGenerateMipmap(GL_TEXTURE_2D);
    if (!havePrev) { havePrev = true; return eglSwapBuffers(d, s); }

    glBindVertexArray(vao);
    bindTex(prev, cur);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[2]); glViewport(0, 0, std::max(1, W / 16), std::max(1, H / 16));
    glUseProgram(flowProg);
    glUniform2f(glGetUniformLocation(flowProg, "px"), 1.f / W, 1.f / H);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    for (int i = 1; i < MULT; i++) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0); glViewport(0, 0, W, H);
        glUseProgram(warpProg); bindTex(prev, cur);
        glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, tex[2]);
        glUniform2f(glGetUniformLocation(warpProg, "px"), 1.f / W, 1.f / H);
        glUniform1f(glGetUniformLocation(warpProg, "t"), float(i) / MULT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        eglSwapBuffers(d, s);
    }
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[cur]); glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    return eglSwapBuffers(d, s);
}

// --- Hook por GOT: cambia las importaciones de eglSwapBuffers ---
static int patch(dl_phdr_info* m, size_t, void* self) {
    if ((void*)m->dlpi_addr == self) return 0;
    const ElfW(Dyn)* dyn = nullptr;
    for (int i = 0; i < m->dlpi_phnum; i++)
        if (m->dlpi_phdr[i].p_type == PT_DYNAMIC)
            dyn = (const ElfW(Dyn)*)(m->dlpi_addr + m->dlpi_phdr[i].p_vaddr);
    if (!dyn) return 0;
    const ElfW(Sym)* sym = nullptr; const char* str = nullptr;
    const ElfW(Rela)* rel[2] = {}; size_t n[2] = {};
    for (; dyn->d_tag != DT_NULL; dyn++) {
        auto p = m->dlpi_addr + dyn->d_un.d_ptr;
        switch (dyn->d_tag) {
            case DT_SYMTAB: sym = (const ElfW(Sym)*)p; break;
            case DT_STRTAB: str = (const char*)p; break;
            case DT_JMPREL: rel[0] = (const ElfW(Rela)*)p; break;
            case DT_PLTRELSZ: n[0] = dyn->d_un.d_val / sizeof(ElfW(Rela)); break;
            case DT_RELA: rel[1] = (const ElfW(Rela)*)p; break;
            case DT_RELASZ: n[1] = dyn->d_un.d_val / sizeof(ElfW(Rela)); break;
        }
    }
    if (!sym || !str) return 0;
    for (int k = 0; k < 2; k++) for (size_t i = 0; i < n[k]; i++) {
        auto si = ELF64_R_SYM(rel[k][i].r_info);
        if (!si || strcmp(str + sym[si].st_name, "eglSwapBuffers")) continue;
        void** slot = (void**)(m->dlpi_addr + rel[k][i].r_offset);
        if (*slot == (void*)hooked) continue;
        uintptr_t page = (uintptr_t)slot & ~((uintptr_t)getpagesize() - 1);
        if (mprotect((void*)page, getpagesize(), PROT_READ | PROT_WRITE)) continue;
        *slot = (void*)hooked;
        LOG("hook en %s", m->dlpi_name);
    }
    return 0;
}

__attribute__((constructor)) static void start() {
    std::thread([] {
        Dl_info me{}; dladdr((void*)start, &me);
        for (int i = 0; i < 120; i++) { dl_iterate_phdr(patch, me.dli_fbase); usleep(500000); }
    }).detach();
}
