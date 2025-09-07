#!/usr/bin/env python3
"""
从JSON文件生成文本报告脚本
从data/outputs/Y_L12_cn/extractor_output/Y_L12_cn_extract_data.json中加载数据，
输出一个txt报告，打印每一页所有text类型box的文本，中间用换行符连接
"""

import json
import sys
from pathlib import Path


def load_extract_data_from_json(json_file_path: Path):
    """
    从JSON文件加载提取数据
    
    Args:
        json_file_path: JSON文件路径
        
    Returns:
        dict: 解析后的JSON数据
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"✅ 成功从JSON文件加载数据: {json_file_path}")
        return data
    except Exception as e:
        print(f"❌ 从JSON文件加载数据失败: {e}")
        return None


def generate_text_report(data):
    """
    生成文本报告
    
    Args:
        data: JSON数据
        
    Returns:
        str: 文本报告内容
    """
    if not data:
        return "❌ 无法生成报告：数据为空"
    
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("日语学习文档文本提取报告")
    report_lines.append("=" * 80)
    report_lines.append(f"源文件: {data['source']['file']}")
    report_lines.append(f"提取时间: {data['extracted_at']}")
    report_lines.append(f"总页数: {len(data['pages'])}")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    # 遍历每一页
    for page in data['pages']:
        page_index = page['index']
        report_lines.append(f"第 {page_index} 页")
        report_lines.append("-" * 40)
        
        # 收集该页所有text类型的box
        text_boxes = []
        for box in page['boxes']:
            if box.get('text', '').strip():
                text_boxes.append(box['text'].strip())
        
        if text_boxes:
            # 用换行符连接所有文本
            page_text = '\n'.join(text_boxes)
            report_lines.append(page_text)
        else:
            report_lines.append("(该页无文本内容)")
        
        report_lines.append("")
        report_lines.append("")
    
    return '\n'.join(report_lines)


def save_report_to_file(report_content, output_file_path):
    """
    保存报告到文件
    
    Args:
        report_content: 报告内容
        output_file_path: 输出文件路径
    """
    try:
        with open(output_file_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        print(f"✅ 报告已保存到: {output_file_path}")
    except Exception as e:
        print(f"❌ 保存报告失败: {e}")


def main():
    """主函数"""
    # 设置文件路径
    json_file_path = Path("data/outputs/Y_L12_cn/extractor_output/Y_L12_cn_extract_data.json")
    output_file_path = Path("data/outputs/Y_L12_cn_text_report.txt")
    
    print("🚀 开始生成文本报告...")
    print(f"📁 输入文件: {json_file_path}")
    print(f"📄 输出文件: {output_file_path}")
    
    # 检查输入文件是否存在
    if not json_file_path.exists():
        print(f"❌ 输入文件不存在: {json_file_path}")
        return
    
    # 加载JSON数据
    data = load_extract_data_from_json(json_file_path)
    if not data:
        return
    
    # 生成报告
    print("📝 生成文本报告...")
    report_content = generate_text_report(data)
    
    # 保存报告
    save_report_to_file(report_content, output_file_path)
    
    # 显示统计信息
    if data:
        total_pages = len(data['pages'])
        total_text_boxes = 0
        for page in data['pages']:
            text_count = sum(1 for box in page['boxes'] 
                           if box.get('text', '').strip())
            total_text_boxes += text_count
        
        print(f"📊 统计信息:")
        print(f"  - 总页数: {total_pages}")
        print(f"  - 总文本box数: {total_text_boxes}")
        print(f"  - 平均每页文本box数: {total_text_boxes / total_pages:.1f}")
    
    print("🎉 文本报告生成完成！")


if __name__ == "__main__":
    main()
