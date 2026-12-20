import numpy as np, time
print("numpy", np.__version__)
try:
    np.show_config()
except Exception as e:
    print(e)
rng = np.random.default_rng(7)
for M,K,N in [(1024,204,612),(1024,204,816),(1024,512,512),(2048,1024,1024),(4096,2048,2048)]:
    a = rng.standard_normal((M,K)).astype(np.float32)
    b = rng.standard_normal((K,N)).astype(np.float32)
    a@b
    reps = 50 if M>=2048 else 200
    t=time.perf_counter()
    for _ in range(reps): c=a@b
    dt=(time.perf_counter()-t)/reps
    print(f"{M}x{K}x{N} {dt*1e3:8.3f} ms {2*M*K*N/dt/1e9:7.1f} GFLOPS")
print("COMPLETED SUCCESS!!!")
