import os
import sys

# 配置环境变量解决网络问题
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['HF_HUB_DISABLE_SSL'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '0'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 使用国内镜像

from PIL import Image
import torch
import warnings
warnings.filterwarnings('ignore')

class OCREngine:
    def __init__(self):
        """初始化轻量级OCR引擎"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"使用设备: {self.device}")
        
        print("=" * 60)
        print("正在初始化OCR引擎...")
        print("=" * 60)
        
        # 方案1: 尝试使用HuggingFace的TrOCR模型
        try:
            print("\n[方案1] 尝试加载TrOCR模型...")
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            
            self.processor = TrOCRProcessor.from_pretrained(
                "microsoft/trocr-small-printed",
                cache_dir="./models",
                use_fast=False,
                force_download=False,
                resume_download=True
            )
            print("  ✓ Processor加载完成")
            
            self.model = VisionEncoderDecoderModel.from_pretrained(
                "microsoft/trocr-small-printed",
                cache_dir="./models",
                force_download=False,
                resume_download=True
            ).to(self.device)
            print("  ✓ Model加载完成")
            
            self.engine_type = "trocr"
            print("  ✓ TrOCR引擎初始化成功")
            
        except Exception as e:
            print(f"  ✗ 加载失败: {str(e)[:100]}...")
            
            # 方案2: 尝试使用pytesseract
            try:
                print("\n[方案2] 尝试加载Tesseract OCR...")
                import pytesseract
                self.engine_type = "tesseract"
                print("  ✓ Tesseract引擎初始化成功")
                print("  注意: Tesseract需要额外安装，请确保已安装tesseract-OCR")
                print("  下载地址: https://github.com/UB-Mannheim/tesseract/wiki")
                
            except Exception as e2:
                print(f"  ✗ 加载失败: {e2}")
                
                # 方案3: 模拟OCR（用于演示）
                print("\n[方案3] 启用模拟模式（用于功能演示）...")
                self.engine_type = "simulation"
                print("  ✓ 模拟模式已启用")
                print("  注意: 模拟模式仅用于功能演示，不进行真实识别")
    
    def recognize(self, image: Image.Image) -> str:
        """识别图片中的文字"""
        if image.mode != "RGB":
            image = image.convert("RGB")
            
        if self.engine_type == "trocr":
            # TrOCR推理
            pixel_values = self.processor(
                image, 
                return_tensors="pt"
            ).pixel_values.to(self.device)
            
            generated_ids = self.model.generate(pixel_values)
            generated_text = self.processor.batch_decode(
                generated_ids, 
                skip_special_tokens=True
            )[0]
            
        elif self.engine_type == "tesseract":
            # Tesseract推理
            import pytesseract
            # Windows下可能需要指定tesseract路径
            # pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
            generated_text = pytesseract.image_to_string(image, lang='chi_sim+eng')
            
        else:
            # 模拟模式
            generated_text = (
                "[模拟模式] 这是一个模拟的OCR识别结果。\n"
                "实际使用请安装HuggingFace模型或Tesseract OCR。\n"
                "\n"
                "图片信息:\n"
                f"  - 尺寸: {image.size}\n"
                f"  - 模式: {image.mode}\n"
                "\n"
                "如需真实识别，请:\n"
                "1. 确保网络连接正常，可访问HuggingFace\n"
                "2. 或安装Tesseract OCR并添加到系统PATH"
            )
        
        return generated_text

if __name__ == "__main__":
    try:
        ocr = OCREngine()
        print("\n" + "=" * 60)
        print("OCR引擎初始化测试完成!")
        print("=" * 60)
    except Exception as e:
        print(f"\n初始化失败: {e}")
        sys.exit(1)
