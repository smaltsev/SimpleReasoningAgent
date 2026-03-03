import os
import requests
import json
import math
from enum import Enum


PROXYAPI_KEY = os.getenv("PROXYAPI_KEY")
if not PROXYAPI_KEY:
    raise ValueError("Нужно установить переменную окружения PROXYAPI_KEY для доступа к LLM ")



class ProxyChatGPTClient:
    def __init__(self):
        self.api_key = PROXYAPI_KEY
        self.url = "https://api.proxyapi.ru/openai/v1/chat/completions"

    def chat(self, messages, functions=None):
        """
        4o-mini 
        """
        clean_messages = []
        for m in messages:
            role = m.get("role")
            if role not in ("system", "user", "assistant", "function"):
                continue

            msg = {"role": role}
            if "content" in m and m["content"] is not None:
                msg["content"] = m["content"]
            if role == "assistant" and "function_call" in m:
                msg["function_call"] = m["function_call"]
            if role == "function" and "name" in m:
                msg["name"] = m["name"]
            clean_messages.append(msg)

        payload = {
            "model": "gpt-4o-mini",
            "messages": clean_messages,
            "temperature": 0,
           "max_tokens": 500
        }
        if functions:
            payload["functions"] = functions

        try:
            response = requests.post(
                self.url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]
        except requests.exceptions.RequestException as e:
            print(f"LLM API error: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"Response body: {e.response.text}")
            raise


# ============================================================
# тулзы
# ============================================================
class WikipediaTool:
    API_URL = "https://ru.wikipedia.org/w/api.php"

    def search(self, title: str) -> str:
        """ищет по вики, возвращает только текст"""
        params = {
            "action": "query",
            "format": "json",
            "prop": "extracts",
            "explaintext": True,
            "titles": title,
            "redirects": 1
        }
        headers = {"User-Agent": "StateMachineAgent/1.0", "Accept-Language": "ru"}
        try:
            r = requests.get(self.API_URL, params=params, headers=headers, timeout=10)
            r.raise_for_status()
            data = r.json()
            pages = data["query"]["pages"]
            page = next(iter(pages.values()))
            extract = page.get("extract", "")
            if not extract:
                return f"Текст не найден для '{title}'."
            return extract
        except requests.RequestException as e:
            return f"Wikipedia error: {str(e)}"


class CalculatorTool:
    def eval(self, expression: str) -> str:
        try:
            result = eval(expression, {"__builtins__": {}, "math": math})
            return str(result)
        except Exception as e:
            return f"Calculation error: {str(e)}"


# ============================================================
# состояния
# ============================================================
class AgentState(Enum):
    THINK = 1
    TOOL = 2
    OBSERVE = 3


# ============================================================
# агент
# ============================================================
class StateMachineAgent:
    def __init__(self, max_steps=10):
        self.llm = ProxyChatGPTClient()
        self.wiki = WikipediaTool()
        self.calc = CalculatorTool()
        self.max_steps = max_steps
        self.pending_tool_call = None  

        self.functions = [
            {
                "name": "wikipedia_search",
                "description": "Search Wikipedia page by title (use exact title, in Russian if the question is in Russian)",
                "parameters": {
                    "type": "object",
                    "properties": {"title": {"type": "string"}},
                    "required": ["title"]
                }
            },
            {
                "name": "calculator",
                "description": "Evaluate a mathematical expression (use Python syntax, e.g., 10/3, math.sqrt(16))",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"]
                }
            },
            {
                "name": "final_answer",
                "description": "Provide the final answer to the user's question",
                "parameters": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"]
                }
            }
        ]

        self.system_prompt = """
You are a reasoning assistant that answers questions by thinking step by step.
You have access to the following tools:
- wikipedia_search(title): search for a Wikipedia page by its exact title (use Russian titles if the question is in Russian).
- calculator(expression): evaluate a mathematical expression (use Python syntax, e.g., 10/3, math.sqrt(16)).
- final_answer(answer): call this when you have reached the final answer.

Always reason aloud. If you need information, call the appropriate tool. Do not repeat the same tool call with the same arguments.
When you have all necessary information, perform the calculation and call final_answer with the result.
"""

        self.executed_tools = {}  # история

    def execute_tool(self, name, arguments):
        """ """
        key = (name, json.dumps(arguments, sort_keys=True))
        if key in self.executed_tools:
            return self.executed_tools[key]

        if name == "wikipedia_search":
            result = self.wiki.search(arguments.get("title", ""))
        elif name == "calculator":
            result = self.calc.eval(arguments.get("expression", ""))
        else:
            raise ValueError(f"Вызван неизвестный инструмент: {name}")

        self.executed_tools[key] = result
        return result

    def run(self, question):
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question}
        ]
        state = AgentState.THINK

        for step in range(self.max_steps):
            print(f"\n[ШАГ {step+1}] State: {state.name}")

            if state == AgentState.THINK:
                response = self.llm.chat(messages, functions=self.functions)
                content = response.get("content") or ""
                print(f"[LLM]: {content[:200]}...")

                if "function_call" in response:
                    func_call = response["function_call"]
                    func_name = func_call["name"]
                    func_args = json.loads(func_call.get("arguments", "{}"))

                    if func_name == "final_answer":
                        answer = func_args.get("answer", "")
                        print(f"[Финальный ответ]: {answer}")
                        return answer

                    messages.append(response)
                    # сохраняем, что использовать:
                    self.pending_tool_call = (func_name, func_args)
                    state = AgentState.TOOL
                    continue
                else:
                    # если не вызов инструмента, то думаем:
                    messages.append(response)
                    # остаемся в THINK 
                    continue

            elif state == AgentState.TOOL:
                # вызываем инструмент:
                func_name, func_args = self.pending_tool_call
                self.pending_tool_call = None
                result = self.execute_tool(func_name, func_args)

                # сохраняем результат вызова:
                messages.append({
                    "role": "function",
                    "name": func_name,
                    "content": result
                })
                print(f"[TOOL] {func_name} executed with {func_args}, result: {result[:400]}")
                state = AgentState.OBSERVE
                continue

            elif state == AgentState.OBSERVE:
                # не используется пока
                state = AgentState.THINK
                continue

        # Если достигли макс шагов, надо какой-то результат выдать:
        print("\n[WARNING] Достигнуто максимальное количество шагов размышления. Готовлю ответ с тем что есть...")
        messages.append({
            "role": "user",
            "content": "Based on all the information above, please provide the final answer to the original question."
        })
        final_response = self.llm.chat(messages, functions=self.functions)
        if "function_call" in final_response and final_response["function_call"]["name"] == "final_answer":
            args = json.loads(final_response["function_call"].get("arguments", "{}"))
            return args.get("answer", "")
        return final_response.get("content", "Agent did not converge.")


# ============================================================
# MAIN
# ============================================================
#if __name__ == "__main__":
#    agent = StateMachineAgent(max_steps=10)
#    question = (
#        "Сколько понадобится времени гепарду, чтобы пересечь Москву-реку "
#        "по Большому Каменному мосту с максимальной скоростью? "
#        "Используй все необходимые данные и рассчитай время."
#    )
#    answer = agent.run(question)
#    print("\n" + "="*50)
#    print("Ответ:")
#    print(answer)
#    print("="*50)
#    
    
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Простой ризонинг агент на питоне")
    parser.add_argument("question", nargs="?", type=str,
                        default="Сколько понадобится времени гепарду, чтобы пересечь Москву-реку "
                                "по Большому Каменному мосту с максимальной скоростью? "
                                "Используй все необходимые данные и рассчитай время.",
                        help="Задайте вопрос в кавычках")
    parser.add_argument("--max-steps", type=int, default=30, help="Количество шагов размышления")
    args = parser.parse_args()

    agent = StateMachineAgent(max_steps=args.max_steps)
    answer = agent.run(args.question)

    print("\n" + "="*50)
    print("Итоговый ответ:")
    print(answer)
    print("="*50)    