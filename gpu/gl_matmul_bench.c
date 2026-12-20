/* HD4600 feasibility bench: OpenGL 4.3+ compute-shader matmul via EGL surfaceless.
   No headers needed beyond libc/libm; links -lEGL -lGL (Debian: libegl1 libgl1,
   build needs gcc only since prototypes are declared here).
   Build: gcc -O2 -o gl_matmul_bench gl_matmul_bench.c -lEGL -lGL -lm
   Run:   ./gl_matmul_bench        (in the desktop session, or with render-node access)
   Prints renderer string (must say HD Graphics 4600 / crocus, NOT llvmpipe),
   verifies against CPU, reports GFLOPS for tok-ai-mini-sized and big matmuls. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
typedef void *EGLDisplay; typedef void *EGLContext; typedef void *EGLConfig; typedef void *EGLSurface;
typedef unsigned int GLuint; typedef int GLint; typedef unsigned int GLenum; typedef char GLchar;
typedef long GLsizeiptr; typedef unsigned char GLboolean;
extern EGLDisplay eglGetPlatformDisplay(GLenum, void*, const long*);
extern GLboolean eglInitialize(EGLDisplay, GLint*, GLint*);
extern GLboolean eglBindAPI(GLenum);
extern GLboolean eglChooseConfig(EGLDisplay, const GLint*, EGLConfig*, GLint, GLint*);
extern EGLContext eglCreateContext(EGLDisplay, EGLConfig, EGLContext, const GLint*);
extern GLboolean eglMakeCurrent(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
extern void *eglGetProcAddress(const char*);
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#define EGL_OPENGL_API 0x30A2
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_BIT 0x0008
#define EGL_SURFACE_TYPE 0x3033
#define EGL_PBUFFER_BIT 0x0001
#define EGL_NONE 0x3038
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#define EGL_CONTEXT_MINOR_VERSION 0x3099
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
int main(void){
  EGLDisplay d=eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,NULL,NULL);
  if(!d||!eglInitialize(d,NULL,NULL)){fprintf(stderr,"EGL init failed\n");return 1;}
  eglBindAPI(EGL_OPENGL_API);
  GLint cfgattr[]={EGL_RENDERABLE_TYPE,EGL_OPENGL_BIT,EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,EGL_NONE};
  EGLConfig cfg; GLint n=0;
  if(!eglChooseConfig(d,cfgattr,&cfg,1,&n)||!n){fprintf(stderr,"no EGL config\n");return 1;}
  GLint ctxattr[]={EGL_CONTEXT_MAJOR_VERSION,4,EGL_CONTEXT_MINOR_VERSION,3,EGL_NONE};
  EGLContext ctx=eglCreateContext(d,cfg,NULL,ctxattr);
  if(!ctx||!eglMakeCurrent(d,NULL,NULL,ctx)){fprintf(stderr,"GL 4.3 context failed\n");return 1;}
  LOAD(CreateShader)LOAD(ShaderSource)LOAD(CompileShader)LOAD(GetShaderiv)LOAD(GetShaderInfoLog)
  LOAD(CreateProgram)LOAD(AttachShader)LOAD(LinkProgram)LOAD(GetProgramiv)LOAD(UseProgram)
  LOAD(GetUniformLocation)LOAD(Uniform3i)LOAD(GenBuffers)LOAD(BindBuffer)LOAD(BufferData)
  LOAD(BindBufferBase)LOAD(DispatchCompute)LOAD(MemoryBarrier)LOAD(Finish)LOAD(GetString)
  LOAD(GetBufferSubData)LOAD(DeleteBuffers)
  printf("GL_RENDERER: %s\nGL_VERSION: %s\n",pGetString(GL_RENDERER),pGetString(GL_VERSION));
  if(strstr((const char*)pGetString(GL_RENDERER),"llvmpipe"))
    printf("WARNING: llvmpipe = CPU software rendering, NOT the HD4600. Check render node / session.\n");
  GLuint sh=pCreateShader(GL_COMPUTE_SHADER);
  pShaderSource(sh,1,&SRC,NULL); pCompileShader(sh);
  GLint ok=0; pGetShaderiv(sh,GL_COMPILE_STATUS,&ok);
  if(!ok){char log[2048];pGetShaderInfoLog(sh,sizeof log,NULL,log);fprintf(stderr,"shader: %s\n",log);return 1;}
  GLuint prog=pCreateProgram(); pAttachShader(prog,sh); pLinkProgram(prog);
  pGetProgramiv(prog,GL_LINK_STATUS,&ok); if(!ok){fprintf(stderr,"link failed\n");return 1;}
  int rc=0;
  rc|=bench(1024,204,612,prog);   /* medium qkv */
  rc|=bench(1024,204,816,prog);   /* medium mlp */
  rc|=bench(1024,512,512,prog);
  rc|=bench(2048,1024,1024,prog);
  rc|=bench(4096,2048,2048,prog);
  printf(rc?"COMPLETELY FAILED!!!\n":"COMPLETED SUCCESS!!!\n");
  return rc;
}
