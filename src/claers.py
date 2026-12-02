import gc
import torch


def clear():
    """Чтобы чистить видеокарту"""
    gc.collect()
    torch.cuda.empty_cache()

    free, total = torch.cuda.mem_get_info()
    print(f"Свободно на GPU: {free / 1024**3:.2f} из {total / 1024**3:.2f} ГиБ")