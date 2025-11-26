from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import torch

path = '/home/ubuntu/.cache/modelscope/hub/models/zixiaoBios/openvla-7b/'
image_path = r"./xxx.png"

processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
vla = AutoModelForVision2Seq.from_pretrained(
    path,
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True
).to("cuda:0")

image: Image.Image = Image.open(image_path)
prompt = "In: what action should the robot take to {<INSTRUCTION>}?\nout"

inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
action = vla.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)

print(action)