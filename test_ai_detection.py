#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI文本检测功能测试脚本
用于测试AI检测API是否正常工作
"""

import requests
import json
import time

def test_ai_detection_api(api_url="http://localhost:5000/api/v1/detect"):
    """测试AI检测API"""
    
    # 测试用例
    test_cases = [
        {
            "name": "人工撰写文本",
            "content": "今天天气很好，我决定去公园散步。路上遇到了几个朋友，我们一起聊天，度过了愉快的下午。"
        },
        {
            "name": "AI生成文本",
            "content": "根据最新的研究数据显示，人工智能技术在医疗领域的应用正在快速发展。基于深度学习的自然语言处理模型在文本分类任务中表现出色，这表明AI技术具有巨大的潜力。"
        },
        {
            "name": "校园文档内容",
            "content": "上海市川沙中学是一所历史悠久的重点中学，成立于1907年。学校秉承'德智体美劳'全面发展的教育理念，致力于培养德才兼备的优秀学生。"
        }
    ]
    
    print("🔍 开始测试AI文本检测API...")
    print(f"API地址: {api_url}")
    print("-" * 50)
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n📝 测试用例 {i}: {test_case['name']}")
        print(f"文本内容: {test_case['content'][:50]}...")
        
        try:
            start_time = time.time()
            response = requests.post(
                api_url,
                json={"content": test_case['content']},
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            end_time = time.time()
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ 检测成功!")
                print(f"   AI生成概率: {result.get('ai_probability', 0):.3f}")
                print(f"   人工撰写概率: {result.get('human_probability', 0):.3f}")
                print(f"   内容类型: {result.get('content_type', 'unknown')}")
                print(f"   置信度: {result.get('confidence', 0):.3f}")
                print(f"   处理时间: {end_time - start_time:.3f}秒")
                print(f"   检测模型: {result.get('model_used', 'unknown')}")
            else:
                print(f"❌ 请求失败: HTTP {response.status_code}")
                print(f"   错误信息: {response.text}")
                
        except requests.exceptions.ConnectionError:
            print("❌ 连接错误: 无法连接到AI检测服务")
            print("   请确保AI检测服务已启动并运行在指定端口")
        except requests.exceptions.Timeout:
            print("❌ 请求超时: 检测服务响应时间过长")
        except Exception as e:
            print(f"❌ 其他错误: {str(e)}")
    
    print("\n" + "=" * 50)
    print("🎯 测试完成!")
    print("\n💡 使用说明:")
    print("1. 确保AI检测服务已启动 (默认端口5000)")
    print("2. 在校园知识库系统中启用AI检测功能")
    print("3. 系统会自动检测引用来源的AI生成概率")
    print("4. 检测结果会显示在回答下方的检测结果区域")

if __name__ == "__main__":
    test_ai_detection_api()
