from dotenv import load_dotenv
load_dotenv()

import json
import os
from openai import OpenAI

client = OpenAI(api_key=os.getenv("API_KEY"), base_url=os.getenv("BASE_URL"))
MODEL = os.getenv("MODEL")

# ---------- 工具函数 ----------
def get_weather(city: str) -> str:
    db = {"北京": 28, "上海": 32, "广州": 35}
    if city not in db:
        return f"没有找到 {city} 的天气数据"
    return f"{city} 当前气温 {db[city]} 摄氏度，晴"

def celsius_to_fahrenheit(celsius: float) -> str:
    return f"{celsius * 9 / 5 + 32:.1f} 华氏度"

# ---------- 工具 Schema ----------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定中国城市的实时气温（摄氏度）。当用户问天气、气温、冷热时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，如 北京、上海"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "celsius_to_fahrenheit",
            "description": "把摄氏度数值换算成华氏度。当用户要求华氏度、或需要单位换算时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "celsius": {"type": "number", "description": "摄氏度数值，只要数字"}
                },
                "required": ["celsius"],
            },
        },
    },
]

TOOL_MAP = {
    "get_weather": get_weather,
    "celsius_to_fahrenheit": celsius_to_fahrenheit,
}

# ---------- Agent Loop ----------
def run_agent(user_input: str, max_steps: int = 6) -> str:
    msgs = [
        {"role": "system", "content": "你是一个助手。需要实时数据或计算时，必须调用工具，不要编造。"},
        {"role": "user", "content": user_input},
    ]

    for step in range(max_steps):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=msgs,
            tools=TOOLS,
            tool_choice="auto",
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            return msg.content

        msgs.append(msg)

        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)
            func = TOOL_MAP.get(name)

            if func is None:
                result = f"错误：不存在名为 {name} 的工具"
            else:
                try:
                    result = func(**args)
                except Exception as e:
                    result = f"工具执行出错：{e}"

            msgs.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            })
            print(f"  [step {step}] 调用 {name}({args}) → {result}")

    return "达到最大步数仍未完成，已中止。"

if __name__ == "__main__":
    print(run_agent("北京今天多少度？请换算成华氏度告诉我"))