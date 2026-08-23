"""
AI 翻译与润色工具
功能：中英互译 / 文本润色 / 连续对话
所属章节：00-零基础入门 / 06-第一个AI应用
运行环境：Python 3.10+
依赖：openai

前置：设置环境变量 DEEPSEEK_API_KEY（示例以 DeepSeek 为例）
  Windows PowerShell: $env:DEEPSEEK_API_KEY = "sk-你的key"

运行：python translator.py
"""
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

SYSTEM_PROMPTS = {
    "翻译": "你是一位专业翻译，将用户输入翻译成英语（输入英文则翻译成中文）。只输出译文，不解释。",
    "润色": "你是一位文字编辑，优化用户输入的文本：更通顺、更专业、更简洁。只输出润色后的文本。",
}


def chat(system_prompt, user_text, temperature=0.3):
    """封装一次对话，返回模型回复"""
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            temperature=temperature,
            max_tokens=1024,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"[调用失败] {e}"


def main():
    print("=== AI 翻译与润色工具 ===")
    print("指令：输入 /翻译 或 /润色 切换模式；输入 退出 结束")

    mode = "翻译"
    while True:
        user_input = input(f"[{mode}] > ").strip()

        if user_input == "退出":
            break
        if user_input in ("/翻译", "/润色"):
            mode = user_input[1:]
            print(f"已切换到：{mode} 模式")
            continue
        if not user_input:
            continue

        result = chat(SYSTEM_PROMPTS[mode], user_input)
        print("---")
        print(result)
        print("---")


if __name__ == "__main__":
    main()
