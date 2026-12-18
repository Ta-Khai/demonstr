import os
import torch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
torch.set_num_threads(2)
