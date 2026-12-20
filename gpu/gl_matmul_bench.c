/* HD4600 feasibility bench: OpenGL 4.3+ compute-shader matmul via EGL.
   Build: gcc -O2 -o gl_matmul_bench gl_matmul_bench.c -lEGL -lGL -lm -ldl
   Run:   ./gl_matmul_bench     (desktop session preferred; see strategies)
          GL_BENCH_PLATFORM=default|device|gbm|surfaceless ./gl_matmul_bench

   v2 (after box run 12-20-2026): glxinfo showed HD Graphics 4600 / GL 4.6
   in the desktop session, CPU OpenBLAS 83.6 GFLOPS at model size / 150.4
   ceiling, but v1 died with a bare "GL 4.3 context failed". v1's faults:
   unchecked eglBindAPI, a pbuffer-only config request on the surfaceless
   platform, no core-profile request, and no eglGetError anywhere, so it
   could not say WHICH step failed. v2 tries, in order, printing the EGL
   error code for every failed step:
     1. default display  (Wayland/X11 session -- glxinfo already works here)
     2. EGL device platform (eglQueryDevicesEXT, each device)
     3. GBM platform on /dev/dri/renderD* (dlopen libgbm, no build dep)
     4. surfaceless Mesa platform (v1's only route)
   Per display: several config shapes x context shapes (4.6 core, 4.3 core,
   4.3 default profile, no version), make-current with no surface, then a
   1x1 pbuffer if the config allows one. A context that lands on llvmpipe
   (CPU software) is rejected and the next strategy tried; llvmpipe numbers
   would be meaningless for the HD4600 question.
   Prints renderer (must say HD Graphics 4600 / crocus), verifies vs CPU,
   reports GFLOPS for tok-ai-mini-sized and big matmuls. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
typedef void *EGLDisplay; typedef void *EGLContext; typedef void *EGLConfig;
typedef void *EGLSurface; typedef void *EGLDeviceEXT;
typedef unsigned int GLuint; typedef int GLint; typedef unsigned int GLenum;
typedef char GLchar; typedef long GLsizeiptr; typedef unsigned char GLboolean;
extern EGLDisplay eglGetDisplay(void*);
extern EGLDisplay eglGetPlatformDisplay(GLenum, void*, const long*);
extern GLboolean eglInitialize(EGLDisplay, GLint*, GLint*);
extern GLboolean eglTerminate(EGLDisplay);
extern GLboolean eglBindAPI(GLenum);
extern GLint eglGetError(void);
extern const char *eglQueryString(EGLDisplay, GLint);
extern GLboolean eglChooseConfig(EGLDisplay, const GLint*, EGLConfig*, GLint, GLint*);
extern EGLContext eglCreateContext(EGLDisplay, EGLConfig, EGLContext, const GLint*);
extern GLboolean eglDestroyContext(EGLDisplay, EGLContext);
extern EGLSurface eglCreatePbufferSurface(EGLDisplay, EGLConfig, const GLint*);
extern GLboolean eglDestroySurface(EGLDisplay, EGLSurface);
extern GLboolean eglMakeCurrent(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
extern void *eglGetProcAddress(const char*);
#define EGL_PLATFORM_X11_KHR        0x31D5
#define EGL_PLATFORM_GBM_KHR        0x31D7
#define EGL_PLATFORM_WAYLAND_KHR    0x31D8
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#define EGL_PLATFORM_DEVICE_EXT     0x313F
#define EGL_OPENGL_API 0x30A2
#define EGL_VENDOR 0x3053
#define EGL_VERSION 0x3054
#define EGL_EXTENSIONS 0x3055
#define EGL_DRM_DEVICE_FILE_EXT 0x3233
#define EGL_DRM_RENDER_NODE_FILE_EXT 0x3377
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_BIT 0x0008
#define EGL_SURFACE_TYPE 0x3033
#define EGL_PBUFFER_BIT 0x0001
#define EGL_WIDTH 0x3057
#define EGL_HEIGHT 0x3056
#define EGL_NONE 0x3038
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#define EGL_CONTEXT_MINOR_VERSION 0x3099
#define EGL_CONTEXT_OPENGL_PROFILE_MASK 0x30FD
#define EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT 0x00000001
#define EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT 0x00000002
#define GL_COMPUTE_SHADER 0x91B9
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#define GL_DYNAMIC_DRAW 0x88E8
#define GL_STATIC_DRAW 0x88E4
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_SHADER_STORAGE_BARRIER_BIT 0x2000
#define GL_RENDERER 0x1F01
#define GL_VERSION 0x1F02
static GLuint (*pCreateShader)(GLenum); static void (*pShaderSource)(GLuint,GLint,const GLchar*const*,const GLint*);
static void (*pCompileShader)(GLuint); static void (*pGetShaderiv)(GLuint,GLenum,GLint*);
static void (*pGetShaderInfoLog)(GLuint,int,int*,char*);
static GLuint (*pCreateProgram)(void); static void (*pAttachShader)(GLuint,GLuint);
static void (*pLinkProgram)(GLuint); static void (*pGetProgramiv)(GLuint,GLenum,GLint*);
static void (*pUseProgram)(GLuint); static GLint (*pGetUniformLocation)(GLuint,const char*);
static void (*pUniform3i)(GLint,GLint,GLint,GLint);
static void (*pGenBuffers)(int,GLuint*); static void (*pBindBuffer)(GLenum,GLuint);
static void (*pBufferData)(GLenum,GLsizeiptr,const void*,GLenum);
static void (*pBindBufferBase)(GLenum,GLuint,GLuint);
static void (*pDispatchCompute)(GLuint,GLuint,GLuint); static void (*pMemoryBarrier)(GLenum);
static void (*pFinish)(void); static const unsigned char* (*pGetString)(GLenum);
static void (*pGetBufferSubData)(GLenum,long,GLsizeiptr,void*);
static void (*pDeleteBuffers)(int,const GLuint*);
#define LOAD(n) p##n = eglGetProcAddress("gl" #n); if(!p##n){fprintf(stderr,"missing gl%s\n",#n);return 1;}
static const char *SRC =
"#version 430\n"
"layout(local_size_x=16,local_size_y=16) in;\n"
"layout(std430,binding=0) readonly buffer A{float a[];};\n"
"layout(std430,binding=1) readonly buffer B{float b[];};\n"
"layout(std430,binding=2) writeonly buffer C{float c[];};\n"
"uniform ivec3 dims; /* M K N */\n"
"shared float ta[16][16]; shared float tb[16][16];\n"
"void main(){\n"
" int row=int(gl_GlobalInvocationID.y), col=int(gl_GlobalInvocationID.x);\n"
" int lr=int(gl_LocalInvocationID.y), lc=int(gl_LocalInvocationID.x);\n"
" float acc=0.0;\n"
" for(int t=0;t<dims.y;t+=16){\n"
"  ta[lr][lc]=(row<dims.x && t+lc<dims.y)?a[row*dims.y+t+lc]:0.0;\n"
"  tb[lr][lc]=(t+lr<dims.y && col<dims.z)?b[(t+lr)*dims.z+col]:0.0;\n"
"  barrier();\n"
"  for(int k=0;k<16;k++) acc+=ta[lr][k]*tb[k][lc];\n"
"  barrier();\n"
" }\n"
" if(row<dims.x && col<dims.z) c[row*dims.z+col]=acc;\n"
"}\n";
static double now(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
static int bench(int M,int K,int N,GLuint prog){
  float *a=malloc(4ull*M*K),*b=malloc(4ull*K*N),*c=malloc(4ull*M*N);
  srand(7); for(long i=0;i<(long)M*K;i++)a[i]=(rand()%200-100)/100.0f;
  for(long i=0;i<(long)K*N;i++)b[i]=(rand()%200-100)/100.0f;
  GLuint buf[3]; pGenBuffers(3,buf);
  const void*src[3]={a,b,NULL}; long sz[3]={4l*M*K,4l*K*N,4l*M*N};
  for(int i=0;i<3;i++){pBindBuffer(GL_SHADER_STORAGE_BUFFER,buf[i]);
    pBufferData(GL_SHADER_STORAGE_BUFFER,sz[i],src[i],i<2?GL_STATIC_DRAW:GL_DYNAMIC_DRAW);
    pBindBufferBase(GL_SHADER_STORAGE_BUFFER,i,buf[i]);}
  pUseProgram(prog); pUniform3i(pGetUniformLocation(prog,"dims"),M,K,N);
  GLuint gx=(N+15)/16, gy=(M+15)/16;
  pDispatchCompute(gx,gy,1); pMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT); pFinish();
  pBindBuffer(GL_SHADER_STORAGE_BUFFER,buf[2]);
  pGetBufferSubData(GL_SHADER_STORAGE_BUFFER,0,sz[2],c);
  double maxerr=0; /* spot-check 64 outputs on CPU */
  for(int s=0;s<64;s++){int r=rand()%M,col=rand()%N;double ref=0;
    for(int k=0;k<K;k++)ref+=(double)a[r*K+k]*b[k*N+col];
    double e=fabs(ref-c[r*N+col]); if(e>maxerr)maxerr=e;}
  int reps = (M>=2048)?50:200;
  double t0=now();
  for(int i=0;i<reps;i++){pDispatchCompute(gx,gy,1);pMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);}
  pFinish(); double dt=(now()-t0)/reps;
  printf("%5dx%-5dx%-5d %8.3f ms  %7.1f GFLOPS  maxerr=%.4f %s\n",M,K,N,dt*1e3,
         2.0*M*K*N/dt/1e9,maxerr,maxerr<0.05?"OK":"MISMATCH");
  pDeleteBuffers(3,buf); free(a);free(b);free(c);
  return maxerr<0.05?0:1;
}
/* ---- EGL strategy ladder ---- */
static int load_gl(void){
  LOAD(CreateShader)LOAD(ShaderSource)LOAD(CompileShader)LOAD(GetShaderiv)LOAD(GetShaderInfoLog)
  LOAD(CreateProgram)LOAD(AttachShader)LOAD(LinkProgram)LOAD(GetProgramiv)LOAD(UseProgram)
  LOAD(GetUniformLocation)LOAD(Uniform3i)LOAD(GenBuffers)LOAD(BindBuffer)LOAD(BufferData)
  LOAD(BindBufferBase)LOAD(DispatchCompute)LOAD(MemoryBarrier)LOAD(Finish)LOAD(GetString)
  LOAD(GetBufferSubData)LOAD(DeleteBuffers)
  return 0;
}
/* Try to get a current GL>=4.3 context on display d. Returns 1 on success
   (context left current), 0 after printing why each shape failed. */
static int try_display(const char *name, EGLDisplay d){
  if(!d){printf("[%s] no display (eglGetError=0x%x)\n",name,eglGetError());return 0;}
  GLint major=0,minor=0;
  if(!eglInitialize(d,&major,&minor)){
    printf("[%s] eglInitialize failed (eglGetError=0x%x)\n",name,eglGetError());return 0;}
  printf("[%s] EGL %d.%d vendor=%s\n",name,major,minor,eglQueryString(d,EGL_VENDOR));
  const char *ext=eglQueryString(d,EGL_EXTENSIONS);
  printf("[%s] surfaceless_context=%s\n",name,
         (ext&&strstr(ext,"EGL_KHR_surfaceless_context"))?"yes":"no");
  if(!eglBindAPI(EGL_OPENGL_API)){
    printf("[%s] eglBindAPI(OpenGL) failed (eglGetError=0x%x)\n",name,eglGetError());
    eglTerminate(d);return 0;}
  static const GLint cfgsets[][7]={
    {EGL_RENDERABLE_TYPE,EGL_OPENGL_BIT,EGL_NONE,0,0,0,0},
    {EGL_RENDERABLE_TYPE,EGL_OPENGL_BIT,EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,EGL_NONE,0,0},
    {EGL_NONE,0,0,0,0,0,0}};
  static const char *cfgnames[]={"opengl-any-surface","opengl-pbuffer","any"};
  static const GLint ctxsets[][9]={
    {EGL_CONTEXT_MAJOR_VERSION,4,EGL_CONTEXT_MINOR_VERSION,6,
     EGL_CONTEXT_OPENGL_PROFILE_MASK,EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,EGL_NONE,0,0},
    {EGL_CONTEXT_MAJOR_VERSION,4,EGL_CONTEXT_MINOR_VERSION,3,
     EGL_CONTEXT_OPENGL_PROFILE_MASK,EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,EGL_NONE,0,0},
    {EGL_CONTEXT_MAJOR_VERSION,4,EGL_CONTEXT_MINOR_VERSION,3,EGL_NONE,0,0,0,0},
    {EGL_CONTEXT_MAJOR_VERSION,4,EGL_CONTEXT_MINOR_VERSION,6,
     EGL_CONTEXT_OPENGL_PROFILE_MASK,EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT,EGL_NONE,0,0},
    {EGL_NONE,0,0,0,0,0,0,0,0}};
  static const char *ctxnames[]={"4.6-core","4.3-core","4.3-default","4.6-compat","default"};
  for(int cs=0;cs<3;cs++){
    EGLConfig cfgs[16]; GLint n=0;
    if(!eglChooseConfig(d,cfgsets[cs],cfgs,16,&n)||!n){
      printf("[%s] config %s: none (eglGetError=0x%x)\n",name,cfgnames[cs],eglGetError());
      continue;}
    for(GLint ci=0;ci<n;ci++)for(int xs=0;xs<5;xs++){
      EGLContext ctx=eglCreateContext(d,cfgs[ci],NULL,ctxsets[xs]);
      if(!ctx){
        if(ci==0)printf("[%s] ctx %s/%s: create failed (eglGetError=0x%x)\n",
                        name,cfgnames[cs],ctxnames[xs],eglGetError());
        continue;}
      EGLSurface surf=NULL;
      if(!eglMakeCurrent(d,NULL,NULL,ctx)){
        GLint e=eglGetError();
        GLint pbattr[]={EGL_WIDTH,1,EGL_HEIGHT,1,EGL_NONE};
        surf=eglCreatePbufferSurface(d,cfgs[ci],pbattr);
        if(!surf||!eglMakeCurrent(d,surf,surf,ctx)){
          if(ci==0)printf("[%s] ctx %s/%s: makeCurrent failed surfaceless "
                          "(0x%x) and pbuffer (0x%x)\n",
                          name,cfgnames[cs],ctxnames[xs],e,eglGetError());
          if(surf)eglDestroySurface(d,surf);
          eglDestroyContext(d,ctx);continue;}
      }
      if(load_gl()){eglMakeCurrent(d,NULL,NULL,NULL);eglDestroyContext(d,ctx);
                    if(surf)eglDestroySurface(d,surf);
                    eglTerminate(d);return 0;}
      const char *rend=(const char*)pGetString(GL_RENDERER);
      const char *ver=(const char*)pGetString(GL_VERSION);
      printf("[%s] ctx %s/%s%s -> GL_RENDERER: %s\n[%s] GL_VERSION: %s\n",
             name,cfgnames[cs],ctxnames[xs],surf?" (pbuffer)":" (surfaceless)",
             rend?rend:"(null)",name,ver?ver:"(null)");
      if(rend&&strstr(rend,"llvmpipe")){
        printf("[%s] llvmpipe = CPU software, rejecting, trying next strategy\n",name);
        eglMakeCurrent(d,NULL,NULL,NULL);eglDestroyContext(d,ctx);
        if(surf)eglDestroySurface(d,surf);
                    eglTerminate(d);return 0;}
      return 1; /* context current; display intentionally left alive */
    }
  }
  eglTerminate(d);
  return 0;
}
static int try_default(void){
  printf("DISPLAY=%s WAYLAND_DISPLAY=%s XDG_SESSION_TYPE=%s\n",
         getenv("DISPLAY")?getenv("DISPLAY"):"(unset)",
         getenv("WAYLAND_DISPLAY")?getenv("WAYLAND_DISPLAY"):"(unset)",
         getenv("XDG_SESSION_TYPE")?getenv("XDG_SESSION_TYPE"):"(unset)");
  return try_display("default",eglGetDisplay(NULL));
}
static int try_devices(void){
  typedef GLboolean (*QueryDevices)(GLint,EGLDeviceEXT*,GLint*);
  typedef const char *(*QueryDeviceString)(EGLDeviceEXT,GLint);
  QueryDevices qd=(QueryDevices)eglGetProcAddress("eglQueryDevicesEXT");
  QueryDeviceString qs=(QueryDeviceString)eglGetProcAddress("eglQueryDeviceStringEXT");
  if(!qd){printf("[device] eglQueryDevicesEXT unavailable\n");return 0;}
  EGLDeviceEXT devs[8]; GLint n=0;
  if(!qd(8,devs,&n)||!n){printf("[device] no EGL devices (eglGetError=0x%x)\n",eglGetError());return 0;}
  printf("[device] %d device(s)\n",n);
  for(GLint i=0;i<n;i++){
    char name[64]; snprintf(name,sizeof name,"device%d",i);
    if(qs)printf("[%s] drm=%s render=%s\n",name,
                 qs(devs[i],EGL_DRM_DEVICE_FILE_EXT)?qs(devs[i],EGL_DRM_DEVICE_FILE_EXT):"(null)",
                 qs(devs[i],EGL_DRM_RENDER_NODE_FILE_EXT)?qs(devs[i],EGL_DRM_RENDER_NODE_FILE_EXT):"(null)");
    if(try_display(name,eglGetPlatformDisplay(EGL_PLATFORM_DEVICE_EXT,devs[i],NULL)))return 1;
  }
  return 0;
}
static int try_gbm(void){
  void *lib=dlopen("libgbm.so.1",RTLD_NOW);
  if(!lib){printf("[gbm] libgbm.so.1 unavailable: %s\n",dlerror());return 0;}
  typedef void *(*GbmCreate)(int);
  GbmCreate gbm_create=(GbmCreate)dlsym(lib,"gbm_create_device");
  if(!gbm_create){printf("[gbm] gbm_create_device missing\n");return 0;}
  for(int i=128;i<136;i++){
    char path[32]; snprintf(path,sizeof path,"/dev/dri/renderD%d",i);
    int fd=open(path,O_RDWR);
    if(fd<0){if(i==128)printf("[gbm] %s: cannot open (permissions? render group)\n",path);continue;}
    void *gbm=gbm_create(fd);
    if(!gbm){printf("[gbm] gbm_create_device(%s) failed\n",path);close(fd);continue;}
    char name[64]; snprintf(name,sizeof name,"gbm:%s",path);
    if(try_display(name,eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR,gbm,NULL)))return 1;
    close(fd);
  }
  return 0;
}
static int try_surfaceless(void){
  return try_display("surfaceless",
                     eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,NULL,NULL));
}
int main(void){
  const char *force=getenv("GL_BENCH_PLATFORM");
  int ok=0;
  if(force&&!strcmp(force,"default"))ok=try_default();
  else if(force&&!strcmp(force,"device"))ok=try_devices();
  else if(force&&!strcmp(force,"gbm"))ok=try_gbm();
  else if(force&&!strcmp(force,"surfaceless"))ok=try_surfaceless();
  else ok=try_default()||try_devices()||try_gbm()||try_surfaceless();
  if(!ok){
    fprintf(stderr,"no usable GL 4.3+ context on any EGL strategy; "
                   "paste the full output above (it names each failing step)\n");
    printf("COMPLETELY FAILED!!!\n");
    return 1;}
  GLuint sh=pCreateShader(GL_COMPUTE_SHADER);
  pShaderSource(sh,1,&SRC,NULL); pCompileShader(sh);
  GLint oksh=0; pGetShaderiv(sh,GL_COMPILE_STATUS,&oksh);
  if(!oksh){char log[2048];pGetShaderInfoLog(sh,sizeof log,NULL,log);
            fprintf(stderr,"shader: %s\n",log);printf("COMPLETELY FAILED!!!\n");return 1;}
  GLuint prog=pCreateProgram(); pAttachShader(prog,sh); pLinkProgram(prog);
  pGetProgramiv(prog,GL_LINK_STATUS,&oksh);
  if(!oksh){fprintf(stderr,"link failed\n");printf("COMPLETELY FAILED!!!\n");return 1;}
  int rc=0;
  rc|=bench(1024,204,612,prog);   /* medium qkv */
  rc|=bench(1024,204,816,prog);   /* medium mlp */
  rc|=bench(1024,512,512,prog);
  rc|=bench(2048,1024,1024,prog);
  rc|=bench(4096,2048,2048,prog);
  printf(rc?"COMPLETELY FAILED!!!\n":"COMPLETED SUCCESS!!!\n");
  return rc;
}
