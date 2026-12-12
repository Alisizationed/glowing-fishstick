from fastapi import FastAPI
app=FastAPI()
@app.get('/health')
def h():
    import torch
    return {'ok':True,'gpu':torch.cuda.get_device_name(0)}
