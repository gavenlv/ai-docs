# code/04-专家/05-multimodal/text2img.py
"""文生图应用示例：调用图像生成 API（兼容 OpenAI images 风格）。

也可对接本地 Stable Diffusion：POST /sdapi/v1/txt2img（AUTOMATIC1111）。
"""
from openai import OpenAI

client = OpenAI(base_url="https://api.deepseek.com", api_key="sk-xxx")


def gen_image(prompt, size="1024x1024", n=1):
    resp = client.images.generate(
        model="dall-e-3",          # 或替换为本地 SD/SDXL 服务
        prompt=prompt,
        size=size,
        n=n,
    )
    return [item.url for item in resp.data]


def sd_local(prompt, negative="blurry, low quality"):
    """本地 Stable Diffusion（AUTOMATIC1111 WebUI）示例。"""
    import requests
    payload = {
        "prompt": prompt,
        "negative_prompt": negative,
        "steps": 25,
        "width": 768,
        "height": 768,
    }
    r = requests.post("http://localhost:7860/sdapi/v1/txt2img", json=payload)
    images = r.json()["images"]          # base64 列表
    return images


if __name__ == "__main__":
    prompt = "赛博朋克风格的雨夜街道，霓虹灯倒映在湿漉漉的路面"
    print("生成中...")
    urls = gen_image(prompt)
    for u in urls:
        print("图片地址:", u)
