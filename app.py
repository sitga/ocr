import os
import sys

# 配置环境变量解决网络问题
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['HF_HUB_DISABLE_SSL'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '0'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 使用国内镜像

import warnings
warnings.filterwarnings('ignore')

import gradio as gr
from PIL import Image
from ocr_engine import OCREngine

# 初始化OCR引擎
try:
    ocr_engine = OCREngine()
except Exception as e:
    print(f"OCR引擎初始化失败: {e}")
    sys.exit(1)

def ocr_interface(image):
    """Gradio接口函数：处理上传的图片并返回识别结果"""
    if image is None:
        return "请上传一张图片"
    
    try:
        result = ocr_engine.recognize(image)
        return result
    except Exception as e:
        return f"识别出错: {str(e)}"

# 创建Gradio界面
demo = gr.Interface(
    fn=ocr_interface,
    inputs=gr.Image(type="pil", label="上传图片"),
    outputs=gr.Textbox(label="识别结果", lines=10),
    title="轻量化OCR文字识别",
    description="基于PyTorch + HuggingFace的轻量级中英文OCR识别应用，支持CPU运行",
    theme=gr.themes.Soft(),
    examples=[
        # 可以添加示例图片路径
        # ["example1.jpg"],
        # ["example2.png"]
    ]
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
