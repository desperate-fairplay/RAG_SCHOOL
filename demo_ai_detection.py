#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI文本检测功能演示脚本
展示如何在校园知识库系统中集成AI检测功能
"""

import json
import time
from typing import List, Dict

# 模拟AI检测API响应
def mock_ai_detection_api(content: str) -> Dict:
    """模拟AI检测API响应"""
    # 简单的模拟逻辑：根据关键词判断AI生成概率
    ai_keywords = ["根据最新研究", "人工智能", "深度学习", "自然语言处理", "技术发展", "巨大潜力"]
    human_keywords = ["今天", "我", "我们", "朋友", "聊天", "愉快"]
    
    ai_score = 0
    human_score = 0
    
    for keyword in ai_keywords:
        if keyword in content:
            ai_score += 1
    
    for keyword in human_keywords:
        if keyword in content:
            human_score += 1
    
    # 计算概率
    total_keywords = ai_score + human_score
    if total_keywords == 0:
        ai_probability = 0.5
    else:
        ai_probability = ai_score / total_keywords
    
    human_probability = 1.0 - ai_probability
    
    # 确定内容类型
    if ai_probability > 0.7:
        content_type = "ai_generated"
        feedback = "检测到AI生成特征"
    elif ai_probability < 0.3:
        content_type = "human_written"
        feedback = "检测到人工撰写特征"
    else:
        content_type = "mixed"
        feedback = "检测到混合内容特征"
    
    return {
        "success": True,
        "ai_probability": ai_probability,
        "human_probability": human_probability,
        "content_type": content_type,
        "confidence": 0.8,
        "model_used": "mock_detector",
        "detection_method": "keyword_analysis",
        "original_content_length": len(content),
        "feedback_message": feedback,
        "processing_time": 0.1,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")
    }

# 模拟文档检索结果
def mock_retrieve_documents(query: str) -> List[Dict]:
    """模拟文档检索结果"""
    mock_docs = [
        {
            "page_content": "根据最新的研究数据显示，人工智能技术在医疗领域的应用正在快速发展。基于深度学习的自然语言处理模型在文本分类任务中表现出色，这表明AI技术具有巨大的潜力。",
            "metadata": {"source": "技术研究报告.pdf"}
        },
        {
            "page_content": "今天天气很好，我决定去公园散步。路上遇到了几个朋友，我们一起聊天，度过了愉快的下午。",
            "metadata": {"source": "个人日记.txt"}
        },
        {
            "page_content": "上海市川沙中学是一所历史悠久的重点中学，成立于1907年。学校秉承'德智体美劳'全面发展的教育理念，致力于培养德才兼备的优秀学生。",
            "metadata": {"source": "学校介绍.pdf"}
        }
    ]
    return mock_docs

# 模拟AI检测功能
def detect_source_content(docs: List[Dict]) -> Dict:
    """检测引用来源内容的AI生成概率"""
    if not docs:
        return {
            "success": False,
            "ai_probability": 0.0,
            "human_probability": 1.0,
            "content_type": "no_sources",
            "confidence": 0.0,
            "error": "没有引用来源"
        }
    
    # 提取所有文档内容
    all_content = []
    for doc in docs:
        content = doc["page_content"].strip()
        if len(content) > 50:
            all_content.append(content)
    
    if not all_content:
        return {
            "success": False,
            "ai_probability": 0.0,
            "human_probability": 1.0,
            "content_type": "no_content",
            "confidence": 0.0,
            "error": "没有有效内容"
        }
    
    # 合并内容进行检测
    combined_content = "\n\n".join(all_content[:3])
    if len(combined_content) > 2000:
        combined_content = combined_content[:2000] + "..."
    
    # 调用模拟AI检测API
    detection_result = mock_ai_detection_api(combined_content)
    
    # 添加来源信息
    detection_result["source_count"] = len(docs)
    detection_result["content_length"] = len(combined_content)
    detection_result["sources"] = [doc["metadata"].get('source', '未知来源') for doc in docs]
    
    return detection_result

def display_detection_results(detection_result: Dict):
    """显示检测结果"""
    print("\n" + "="*60)
    print("🔍 AI生成检测结果")
    print("="*60)
    
    if detection_result.get("success", False):
        ai_prob = detection_result.get("ai_probability", 0.0)
        human_prob = detection_result.get("human_probability", 1.0)
        confidence = detection_result.get("confidence", 0.0)
        content_type = detection_result.get("content_type", "unknown")
        model_used = detection_result.get("model_used", "unknown")
        processing_time = detection_result.get("processing_time", 0.0)
        
        # 计算可靠性评分
        reliability_score = 1.0 - ai_prob
        
        # 确定状态
        if ai_prob < 0.3:
            status_text = "人工撰写"
            status_emoji = "✅"
        elif ai_prob < 0.7:
            status_text = "混合内容"
            status_emoji = "⚠️"
        else:
            status_text = "AI生成"
            status_emoji = "🤖"
        
        print(f"\n📊 检测指标:")
        print(f"   {status_emoji} 内容类型: {status_text}")
        print(f"   🤖 AI生成概率: {ai_prob:.3f} ({ai_prob*100:.1f}%)")
        print(f"   👤 人工撰写概率: {human_prob:.3f} ({human_prob*100:.1f}%)")
        print(f"   🛡️ 可靠性评分: {reliability_score:.3f} ({reliability_score*100:.1f}%)")
        print(f"   🎯 检测置信度: {confidence:.3f} ({confidence*100:.1f}%)")
        
        print(f"\n🔧 技术信息:")
        print(f"   🧠 检测模型: {model_used}")
        print(f"   ⏱️ 处理时间: {processing_time:.3f}秒")
        print(f"   📄 来源数量: {detection_result.get('source_count', 0)}")
        print(f"   📏 内容长度: {detection_result.get('content_length', 0)}字符")
        
        if detection_result.get("sources"):
            print(f"\n📚 检测的来源文档:")
            for i, source in enumerate(detection_result["sources"], 1):
                print(f"   {i}. {source}")
        
        print(f"\n💬 反馈信息: {detection_result.get('feedback_message', '无')}")
        
    else:
        error_msg = detection_result.get("error", "检测失败")
        print(f"\n❌ 检测失败: {error_msg}")

def main():
    """主演示函数"""
    print("🎓 校园知识库AI检测功能演示")
    print("="*60)
    
    # 模拟用户查询
    query = "请介绍一下人工智能的发展情况"
    print(f"\n❓ 用户查询: {query}")
    
    # 模拟文档检索
    print("\n🔍 正在检索相关文档...")
    docs = mock_retrieve_documents(query)
    print(f"✅ 检索到 {len(docs)} 个相关文档")
    
    # 显示检索到的文档
    print("\n📄 检索到的文档:")
    for i, doc in enumerate(docs, 1):
        print(f"   {i}. {doc['metadata']['source']}")
        print(f"      内容: {doc['page_content'][:100]}...")
    
    # 进行AI检测
    print("\n🤖 正在进行AI生成检测...")
    detection_result = detect_source_content(docs)
    
    # 显示检测结果
    display_detection_results(detection_result)
    
    print("\n" + "="*60)
    print("🎯 演示完成!")
    print("\n💡 在实际系统中:")
    print("1. 这些检测结果会显示在回答下方的可视化界面中")
    print("2. 用户可以在侧边栏配置AI检测服务地址")
    print("3. 系统会自动检测每次回答的引用来源")
    print("4. 帮助用户评估信息的可靠性和可信度")

if __name__ == "__main__":
    main()
