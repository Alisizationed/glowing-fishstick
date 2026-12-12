
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
    print("capability", torch.cuda.get_device_capability(0))
    try:
        a=torch.randn(4096,4096,device="cuda"); b=torch.randn(4096,4096,device="cuda")
        torch.cuda.synchronize(); print("MATMUL_OK sum=%.1f"%float((a@b).sum().item()))
    except Exception as e:
        print("MATMUL_FAIL:", type(e).__name__, str(e)[:200])
