from service.core.retrieval import retrieve_content
from service.web_search.procss_web_search import store_and_query_snippets
import json
from openai import OpenAI
import os
import re

def extract_json_content(input_str):
    """
    提取字符串中第一个"["和最后一个"]"之间的内容（包括中括号）
    
    Args:
        input_str (str): 需要处理的输入字符串
    
    Returns:
        str or None: 提取的JSON内容，如果没有匹配则返回None
    """
    # 使用正则表达式匹配第一个"["到最后一个"]"之间的内容
    # [\s\S]* 匹配任意字符（包括换行符）
    pattern = r'(\[[\s\S]*\])'
    match = re.search(pattern, input_str)
    
    # 如果匹配成功，返回匹配的内容；否则返回None
    return match.group(1) if match else None

def middle_json_model(prompt):

    client = OpenAI(
        # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
        api_key=os.getenv("DASHSCOPE_API_KEY"), 
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    completion = client.chat.completions.create(
        model="qwen-plus", # 此处以qwen-plus为例，可按需更换模型名称。模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
        messages=[
            {'role': 'system', 'content': 'You are a helpful assistant.'},
            {'role': 'user', 'content': prompt}],
        response_format={"type": "json_object"}
        )
        
    return completion.choices[0].message.content

# rag搜索
def rag(query):
    indexNames ="1"
    rag_results = retrieve_content(indexNames, query)

    return rag_results

# 网页搜索
def web_search_answer(query):
    # 简化版本：直接使用搜索结果，不进行向量化处理
    try:
        from service.web_search.web_search import serper_search, process_search_results
        
        # 直接获取搜索结果
        search_results = serper_search(query)
        snippets, related_questions = process_search_results(search_results)
        
        # 直接返回搜索结果，不需要向量化和相似度计算
        return snippets
        
    except Exception as e:
        print(f"网络搜索失败: {e}")
        return f"网络搜索暂时不可用，错误信息: {str(e)}"

# 销售话术润色专家Agent
def sales_polish_agent(raw_answer, user_query, context):
    """
    专家Agent：负责将原始答案润色为更具吸引力和专业度的销售话术
    """
    prompt = f'''
# 汽车销售润色专家

你是一个顶级的汽车销售顾问。你的任务是将基础的回答润色为极具打动力、专业且富有情感的销售话术。

## 目标车型：星辰电动ES9
## 用户原始问题：{user_query}
## 基础事实内容：
{raw_answer}

## 参考背景知识：
{context}

## 润色要求：
1. **情感连接**：使用温暖、专业的语气，拉近与客户的距离。
2. **场景化**：将技术参数转化为生活场景（例如：不只说“续航600km”，要说“足以支撑您带全家来一场说走就走的周末郊游”）。
3. **突出优势**：强调星辰电动ES9在同级中的核心竞争力（安全、智能、舒适）。
4. **行动号召**：在结尾礼貌地引导客户进行下一步操作（如预约试驾）。
5. **结构清晰**：使用易于阅读的排版。

请直接输出润色后的销售话术，不要包含任何自我介绍或解释。
'''
    client = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    
    completion = client.chat.completions.create(
        model="qwen-plus",
        messages=[
            {'role': 'system', 'content': '你是一个专业的汽车销售润色专家。'},
            {'role': 'user', 'content': prompt}
        ]
    )
    return completion.choices[0].message.content

# ReAct 范式的核心逻辑
def react_agent_step(user_query, scratchpad):
    """
    ReAct单步推理：生成Thought和Action
    """
    prompt = f'''
# 汽车销售助手 ReAct 决策模块

你是一个专业的汽车销售助手决策大脑。你需要通过分步思考（Thought）和采取行动（Action）来解决用户的问题。

## 可用工具
1. **本地文档搜索**：搜索本地星辰电动ES9的官方文档。参数应为具体的查询字符串。
2. **网络搜索**：在互联网上搜索实时信息、竞品对比或非官方评测。参数应为具体的查询字符串。

## 推理格式
Thought: 思考我目前知道什么，还需要知道什么。
Action: 工具名称("参数内容")
Observation: 执行工具后获取到的结果。
... (重复上述过程)
Final Answer: 收集完所有必要信息后，给出的最终事实性总结。

## 注意事项
- 每次只输出一个 Thought 和一个 Action。
- 如果已经收集到足够的信息，请直接输出 Final Answer。
- 针对星辰电动ES9的参数，优先使用本地文档搜索。

用户问题: {user_query}

## 推理记录:
{scratchpad}
'''
    client = OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    
    completion = client.chat.completions.create(
        model="qwen-plus",
        messages=[
            {'role': 'system', 'content': '你是一个基于ReAct范式的AI助手。'},
            {'role': 'user', 'content': prompt}
        ],
        stop=["Observation:"]
    )
    return completion.choices[0].message.content

# 初始化OpenAI客户端
def final_answer(user_query):
    client = OpenAI(
        api_key = os.getenv("DASHSCOPE_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    
    scratchpad = ""
    memory_global = []
    max_iterations = 3 # 限制ReAct循环次数防止死循环
    
    raw_fact_summary = ""
    
    # --- ReAct 循环阶段 ---
    for i in range(max_iterations):
        # 1. 决策：生成Thought和Action
        react_output = react_agent_step(user_query, scratchpad)
        scratchpad += react_output
        
        # 解析输出
        if "Final Answer:" in react_output:
            raw_fact_summary = react_output.split("Final Answer:")[1].strip()
            break
            
        # 尝试解析 Action
        action_match = re.search(r'Action: (.*?)\("(.*?)"\)', react_output)
        if action_match:
            action_name = action_match.group(1).strip()
            action_input = action_match.group(2).strip()
            
            # 发送状态给前端
            status_message = {
                "role": "agent",
                "content": f'🤔 {react_output.split("Action:")[0].strip()}\n🚀 正在执行{action_name}: "{action_input}"'
            }
            yield f"event: message\ndata: {json.dumps(status_message)}\n\n"
            
            # 2. 执行 Action
            try:
                if action_name == '本地文档搜索':
                    observation = rag(action_input)
                elif action_name == '网络搜索':
                    observation = web_search_answer(action_input)
                else:
                    observation = f"未知工具: {action_name}"
                
                # 记录到记忆和草稿纸
                obs_str = f"\nObservation: {str(observation)}\n"
                scratchpad += obs_str
                memory_global.append({"提问": action_input, "结果": observation})
                
            except Exception as e:
                scratchpad += f"\nObservation: 执行失败 - {str(e)}\n"
        else:
            # 如果没匹配到Action也没Final Answer，强制结束
            if i == max_iterations - 1:
                raw_fact_summary = "抱歉，我无法通过工具获取更多信息。"
            break

    # 如果没有生成 Final Answer，利用已有信息生成一个
    if not raw_fact_summary:
        raw_fact_summary = f"基于目前收集到的信息：{str(memory_global)}"

    # --- 专家润色阶段 ---
    yield f"event: message\ndata: {json.dumps({'role': 'agent', 'content': '✨ 正在请销售专家进行话术润色...'})}\n\n"
    
    polished_answer = sales_polish_agent(raw_fact_summary, user_query, str(memory_global))
    
    # --- 最终流式输出润色后的结果 ---
    # 使用 deepseek-r1 进行最终的思维展示和流式呈现
    final_prompt = f"""
    你是一个星辰电动ES9的智能销售助手。
    请基于以下经过专家润色的话术，结合你的思考过程，以亲切、专业的口吻回复用户。
    
    专家润色话术：
    {polished_answer}
    
    原始用户问题：{user_query}
    """
    
    completion = client.chat.completions.create(
        model="deepseek-r1",
        messages=[{"role": "user", "content": final_prompt}],
        stream=True
    )
    
    print("\n" + "=" * 20 + "ReAct 推理与润色完成" + "=" * 20 + "\n")
    
    for chunk in completion:
        if chunk.choices[0].finish_reason == "stop":
            yield "event: end\ndata: [DONE]\n\n"
            break
        else:
            delta = chunk.choices[0].delta
            if hasattr(delta, 'content') and delta.content:
                message = {"role": "assistant", "content": delta.content, "thinking": False}
                yield f"event: message\ndata: {json.dumps(message)}\n\n"
            elif hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                message = {"role": "assistant", "content": delta.reasoning_content, "thinking": True}
                yield f"event: message\ndata: {json.dumps(message)}\n\n"


