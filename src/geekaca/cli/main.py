from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Optional

import typer

from geekaca.agents import QuestionAgent, KnowledgeAgent
from geekaca.llm.aliyun_provider import AliyunProvider


app = typer.Typer(help="Geekaca Agents CLI")


def _write_jsonl(objects, out: Optional[Path]) -> None:
    lines = [json.dumps(obj, ensure_ascii=False) for obj in objects]
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")
        typer.echo(f"Wrote {len(lines)} lines to {out}")
    else:
        for line in lines:
            typer.echo(line)


@app.command(name="extract-questions")
def extract_questions(source: Path, batch_size: int = typer.Option(1, help="批量处理页面数量，默认为1（逐页处理）")) -> None:
    """Extract questions from a document and output as JSONL."""
    print("📚 运行 QuestionAgent")
    print("=" * 50)
    
    if not Path(source).exists():
        print(f"❌ 输入文件不存在: {source}")
        print("   请确保PDF文件存在")
        return
    
    print(f"🤖 初始化QuestionAgent (批量大小: {batch_size})...")
    llm_provider = AliyunProvider(model="qwen-max")
    agent = QuestionAgent(llm_provider, image_support=True, batch_size=batch_size)
    print("✅ QuestionAgent初始化成功")
    
    print(f"📄 开始处理文档: {source}")
    questions = agent.extract_questions(source)
    
    if questions:
        print(f"\n✅ 成功提取 {len(questions)} 个题目")
        
        # 6. 保存结果到JSON文件
        output_file = "data/outputs/" + source.stem + "/results/extracted_questions.json"
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        
        # 转换为字典格式以便JSON序列化
        questions_dict = [question.dict() for question in questions]
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(questions_dict, f, ensure_ascii=False, indent=2)

        print(f"\n💾 json文件已保存到: {output_file}")

        # 7. 保存结果到txt文件
        output_file = "data/outputs/" + source.stem + "/results/extracted_questions.txt"
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for i, question in enumerate(questions):
                f.write(f"\n📝 题目 {i+1}:\n")
                f.write(f"  ID: {question.id}\n")
                f.write(f"  主干: {question.stem}\n")
                
                if question.description:
                    f.write(f"  描述: {question.description}\n")
                
                if question.type:
                    f.write(f"  题型: {question.type}\n")
                
                if question.options:
                    f.write(f"  选项:\n")
                    for j, option in enumerate(question.options):
                        f.write(f"    {chr(65+j)}. {option}\n")
                
                if question.answer:
                    f.write(f"  答案: {question.answer}\n")
                
                if question.explanation:
                    f.write(f"  解释: {question.explanation}\n")
                
                if question.images:
                    f.write(f"  图像:\n")
                    for j, image in enumerate(question.images):
                        f.write(f"     图像{j+1}:\n")
                        f.write(f"     大小: {len(base64.b64decode(image.data)) / 1024} KB\n")
                        f.write(f"     置信度: {image.confidence}\n")
                        f.write(f"     原因: {image.reason}\n")
                
                f.write(f"  来源: {question.source.file}\n")
                f.write(f"  提取时间: {question.extracted_at}\n")
                f.write("\n")
        print(f"\n💾 txt报告结果已保存到: {output_file}")
        
    else:
        print("⚠️ 没有提取到题目")
        print("   可能的原因:")
        print("   1. 文档中没有题目内容")
        print("   2. GPT模型无法识别题目格式")
        print("   3. API调用失败")


@app.command(name="extract-knowledge")
def extract_knowledge(source: Path, batch_size: int = typer.Option(1, help="批量处理页面数量，默认为1（逐页处理）")) -> None:
    """Extract knowledge points from a document and output as JSONL."""
    print("📚 运行 KnowledgeAgent")
    print("=" * 50)
    
    if not Path(source).exists():
        print(f"❌ 输入文件不存在: {source}")
        print("   请确保PDF文件存在")
        return
    
    print(f"🤖 初始化KnowledgeAgent (批量大小: {batch_size})...")
    llm_provider = AliyunProvider(model="qwen-max")
    agent = KnowledgeAgent(llm_provider, image_support=True, batch_size=batch_size)
    print("✅ KnowledgeAgent初始化成功")
    
    print(f"📄 开始处理文档: {source}")
    knowledge_points = agent.extract_knowledge(source)
    
    if knowledge_points:
        print(f"\n✅ 成功提取 {len(knowledge_points)} 个知识点")
        
        # 保存结果到JSON文件
        output_file = "data/outputs/" + source.stem + "/results/extracted_knowledge.json"
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        
        # 转换为字典格式以便JSON序列化
        knowledge_dict = [kp.dict() for kp in knowledge_points]
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(knowledge_dict, f, ensure_ascii=False, indent=2)

        print(f"\n💾 json文件已保存到: {output_file}")

        # 保存结果到txt文件
        output_file = "data/outputs/" + source.stem + "/results/extracted_knowledge.txt"
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for i, kp in enumerate(knowledge_points):
                f.write(f"\n📝 知识点 {i+1}:\n")
                f.write(f"  ID: {kp.id}\n")
                f.write(f"  标题: {kp.title}\n")
                f.write(f"  内容: {kp.content}\n")
                
                if kp.images:
                    f.write(f"  图像:\n")
                    for j, image in enumerate(kp.images):
                        f.write(f"     图像{j+1}:\n")
                        f.write(f"     大小: {len(base64.b64decode(image.data)) / 1024} KB\n")
                        f.write(f"     置信度: {image.confidence}\n")
                        f.write(f"     原因: {image.reason}\n")
                
                f.write(f"  来源: {kp.source.file}\n")
                f.write(f"  提取时间: {kp.extracted_at}\n")
                f.write("\n")
        print(f"\n💾 txt报告结果已保存到: {output_file}")
        
    else:
        print("⚠️ 没有提取到知识点")
        print("   可能的原因:")
        print("   1. 文档中没有知识点内容")
        print("   2. GPT模型无法识别知识点格式")
        print("   3. API调用失败")


def main() -> None:
    app()


if __name__ == "__main__":
    main()


