import os
import sys
import traceback
import numpy as np
import pandas as pd
import re
from PIL import Image, ImageEnhance, ImageFilter
from paddleocr import PaddleOCR
from pathlib import Path
from collections import defaultdict
import cv2

os.environ['DISABLE_MODEL_SOURCE_CHECK'] = 'True'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

SUPPORTED_IMAGE_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}

PAGE_BOX_CONFIG = {
    'y_min': 0.75,
    'y_max': 1.0,
    'x_min': 0.2,
    'x_max': 0.8
}
# ---------------------------------------------------------------

global_ocr_engine = None

def preprocess_image(pil_img):
    """图像预处理：增强对比度、锐化、降噪，并自动放大小图"""
    try:
        if pil_img.mode != 'RGB':
            pil_img = pil_img.convert('RGB')
        width, height = pil_img.size
        min_size = 800
        if width < min_size or height < min_size:
            scale = max(min_size / width, min_size / height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            pil_img = pil_img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        enhancer = ImageEnhance.Contrast(pil_img)
        pil_img = enhancer.enhance(2.0)
        enhancer = ImageEnhance.Sharpness(pil_img)
        pil_img = enhancer.enhance(1.5)
        pil_img = pil_img.filter(ImageFilter.MedianFilter(size=3))
        return pil_img
    except Exception as e:
        print(f"    图像预处理失败: {e}")
        return pil_img

def init_ocr_engine():
    global global_ocr_engine
    if global_ocr_engine is not None:
        return global_ocr_engine
    print("[INFO] 初始化 PaddleOCR 引擎 (CPU模式)...")
    try:
        ocr = PaddleOCR(
            use_angle_cls=True,
            lang='ch',
            show_log=False,
            det_db_thresh=0.25,
            det_db_box_thresh=0.3,
            det_db_unclip_ratio=1.8,
            rec_score_thresh=0.2,
            rec_batch_num=16,
            cls_batch_num=32,
            use_gpu=False
        )
        print("✅ PaddleOCR 引擎初始化成功。")
        global_ocr_engine = ocr
        return ocr
    except Exception as e:
        print(f"❌ OCR 引擎初始化失败: {e}")
        traceback.print_exc()
        sys.exit(1)

def extract_text_with_ocr(image_path, ocr_engine):
    """
    提取文本，返回 (full_text, avg_conf, ocr_result)
    ocr_result 是原始结果，包含坐标和文本
    """
    try:
        CONF_THRESHOLD = 0.9
        pil_img = Image.open(image_path).convert('RGB')
        processed_img = preprocess_image(pil_img)
        img_np = np.array(processed_img)
        result = ocr_engine.ocr(img_np, cls=True)

        text_parts = []
        confidences = []
        # 保留原始结果（带坐标）
        ocr_result = result

        if result and isinstance(result, list) and len(result) > 0:
            for line in result[0] if isinstance(result[0], list) else result:
                if isinstance(line, list) and len(line) >= 2:
                    text_info = line[1]
                    if isinstance(text_info, tuple) and len(text_info) == 2:
                        text = text_info[0].strip()
                        conf = text_info[1]
                        if text and conf >= CONF_THRESHOLD:
                            text_parts.append(text)
                            confidences.append(conf)
        full_text = '\n'.join(text_parts)
        avg_conf = np.mean(confidences) if confidences else 0.0
        return full_text, avg_conf, ocr_result
    except Exception as e:
        print(f"    OCR提取失败: {e}")
        traceback.print_exc()
        return "", 0.0, None

def try_parse_markdown_table(text):
    tables = []
    remaining_text = text
    pattern = r'(\|.*\|[\r\n]+\|[\s\-:]+\|[\r\n]+(\|.*\|[\r\n]*)+)'
    matches = re.findall(pattern, text, re.MULTILINE)
    for match in matches:
        table_str = match[0]
        try:
            from io import StringIO
            df = pd.read_csv(StringIO(table_str), sep='|', skipinitialspace=True)
            df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
            if not df.empty:
                tables.append(df)
                remaining_text = remaining_text.replace(table_str, "")
        except Exception:
            continue
    return tables, remaining_text.strip()

# -------------------- 基于坐标框的页码检测（推荐）--------------------
def extract_page_number_from_boxes(ocr_result, img_width, img_height, config=None):
    """
    从 OCR 返回的文本框坐标中筛选底部中间区域的文本块，提取页码数字
    config: 包含 y_min, y_max, x_min, x_max 的字典
    """
    if config is None:
        config = PAGE_BOX_CONFIG
    if not ocr_result or not ocr_result[0]:
        return None

    candidates = []
    for line in ocr_result[0]:
        if not line or len(line) < 2:
            continue
        box = line[0]   # 四个点坐标 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        text_info = line[1]
        if not text_info:
            continue
        text = text_info[0].strip()
        if not text:
            continue

        # 计算文本框的中心点坐标（归一化）
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        center_x = np.mean(xs) / img_width
        center_y = np.mean(ys) / img_height

        # 筛选底部中间区域
        if (center_x > config['x_min'] and center_x < config['x_max'] and
            center_y > config['y_min'] and center_y < config['y_max']):
            # 从文本中提取数字
            nums = re.findall(r'\d+', text)
            if nums:
                candidates.append((nums[0], text, center_y))

    if candidates:
        # 按垂直位置排序，优先取最下方的
        candidates.sort(key=lambda x: x[2], reverse=True)
        # 优先选择包含“页”字的
        for num, full, _ in candidates:
            if '页' in full:
                return num
        return candidates[0][0]
    return None

# -------------------- 基于 OpenCV 的页码检测（保留）--------------------
def detect_page_number_with_opencv(image_path, ocr_engine, config=None, debug=False):
    """
    增强版：对候选区域进行二次预处理，提高小页码识别率
    """
    if config is None:
        config = {
            'top_left': {'x_max': 0.25, 'y_max': 0.15},
            'bottom_mid': {'x_min': 0.1, 'x_max': 0.9, 'y_min': 0.75},
            'bottom_right': {'x_min': 0.7, 'y_min': 0.7}
        }
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 更敏感的二值化
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 15, 5)  # blockSize=15, C=5

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for cnt in contours:
            x, y, w_box, h_box = cv2.boundingRect(cnt)
            # 放宽尺寸限制
            if w_box < 10 or h_box < 6:
                continue
            aspect_ratio = w_box / h_box
            if aspect_ratio > 10 or aspect_ratio < 0.2:
                continue

            center_x = (x + w_box / 2) / w
            center_y = (y + h_box / 2) / h

            is_top_left = (center_x < config['top_left']['x_max'] and
                           center_y < config['top_left']['y_max'])
            is_bottom_mid = (center_x > config['bottom_mid']['x_min'] and
                             center_x < config['bottom_mid']['x_max'] and
                             center_y > config['bottom_mid']['y_min'])
            is_bottom_right = (center_x > config['bottom_right']['x_min'] and
                               center_y > config['bottom_right']['y_min'])

            if is_top_left or is_bottom_mid or is_bottom_right:
                # 裁剪原图 RGB 区域
                crop = img[y:y+h_box, x:x+w_box]
                # 放大到固定宽度（300 像素）
                target_width = 500
                if crop.shape[1] < target_width:
                    scale = target_width / crop.shape[1]
                    new_w = int(crop.shape[1] * scale)
                    new_h = int(crop.shape[0] * scale)
                    crop = cv2.resize(crop, (new_w, new_h))

                # 增强处理：灰度化、CLAHE、二值化、反转、去噪
                crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                crop_gray = clahe.apply(crop_gray)
                _, crop_bin = cv2.threshold(crop_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                crop_bin = cv2.bitwise_not(crop_bin)   # 白底黑字
                crop_bin = cv2.medianBlur(crop_bin, 3)

                # 转为 PIL 并 OCR
                crop_pil = Image.fromarray(crop_bin)
                result = ocr_engine.ocr(np.array(crop_pil), cls=True)

                if result and result[0]:
                    text_parts = []
                    for line in result[0]:
                        if line and line[1]:
                            text = line[1][0].strip()
                            if text:
                                text_parts.append(text)
                    region_text = ' '.join(text_parts)
                    if region_text:
                        nums = re.findall(r'\d+', region_text)
                        if nums:
                            if debug:
                                print(f"  候选区域: 位置=({center_x:.2f},{center_y:.2f}), 文本='{region_text}', 数字={nums[0]}")
                            candidates.append((nums[0], region_text, center_y))

        if candidates:
            candidates.sort(key=lambda x: x[2], reverse=True)
            for num, full, _ in candidates:
                if '页' in full:
                    return num
            return candidates[0][0]

    except Exception as e:
        print(f"OpenCV页码检测异常: {e}")
        traceback.print_exc()
    return None

def process_single_image(image_path, output_folder, ocr_engine):
    print(f"\n开始处理图片: {image_path}")

    try:
        # 提取文本和坐标结果
        ocr_text, ocr_conf, ocr_result = extract_text_with_ocr(image_path, ocr_engine)
        ocr_text = ocr_text.strip()
        ocr_len = len(ocr_text)
        print(f"    OCR提取文本长度: {ocr_len}, 平均置信度: {ocr_conf:.2f}")

        # 获取图像尺寸（用于坐标归一化）
        with Image.open(image_path) as img:
            img_width, img_height = img.size

        page_number = None

        #基于坐标框筛选底部中间区域
        if ocr_result:
            page_number = extract_page_number_from_boxes(ocr_result, img_width, img_height)

        #如果坐标框未找到，尝试 OpenCV 检测
        if not page_number:
            page_number = detect_page_number_with_opencv(image_path, ocr_engine, debug=False)


        if page_number:
            print(f"    ✅ 检测到页码: {page_number}")

        if not ocr_text:
            print(f"  ❌ 未提取到任何内容")
            return {
                'type': 'none',
                'stem': Path(image_path).stem,
                'orig_path': image_path,
                'message': "未提取到任何内容",
                'page_number': page_number
            }

        tables, text_without_tables = try_parse_markdown_table(ocr_text)
        output_dir = os.path.dirname(image_path)
        base_name = Path(image_path).stem

        if tables:
            output_excel_path = os.path.join(output_dir, f"{base_name}_tables.xlsx")
            try:
                with pd.ExcelWriter(output_excel_path, engine='openpyxl') as writer:
                    for idx, df in enumerate(tables):
                        sheet_name = f"Table_{idx + 1}"[:31]
                        df.to_excel(writer, sheet_name=sheet_name, index=False)
                print(f"  ✅ 表格已保存到: {output_excel_path}")
                return {
                    'type': 'excel',
                    'path': output_excel_path,
                    'stem': base_name,
                    'orig_path': image_path,
                    'message': f"表格已保存到: {output_excel_path}",
                    'page_number': page_number
                }
            except Exception as e:
                print(f"  ❌ 保存Excel失败，转为保存文本: {e}")
                tables = []

        output_txt_path = os.path.join(output_dir, f"{base_name}.txt")
        with open(output_txt_path, 'w', encoding='utf-8') as f:
            f.write(ocr_text)
            if page_number:
                f.write(f"\n\n页码: {page_number}")
        print(f"  ✅ 文本已保存到: {output_txt_path}")
        return {
            'type': 'txt',
            'path': output_txt_path,
            'stem': base_name,
            'orig_path': image_path,
            'message': f"文本已保存到: {output_txt_path}",
            'page_number': page_number
        }

    except Exception as e:
        print(f"处理图片 {image_path} 时发生异常: {e}")
        traceback.print_exc()
        return {
            'type': 'error',
            'stem': Path(image_path).stem,
            'orig_path': image_path,
            'message': f"处理失败: {e}",
            'page_number': None
        }

def find_all_images(folder_path):
    image_paths = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if Path(file).suffix.lower() in SUPPORTED_IMAGE_FORMATS:
                image_paths.append(os.path.join(root, file))
    return image_paths

def main():
    print("=" * 60)
    print("智能图片处理系统 (PaddleOCR + 基于坐标的页码检测)")
    print("针对中文文档优化，优先使用文本框坐标筛选页码")
    print("=" * 60)

    folder_path = input("请输入包含图片的文件夹路径: ").strip()
    if not os.path.isdir(folder_path):
        print(f"❌ 错误：'{folder_path}' 不是一个有效的文件夹")
        sys.exit(1)

    print(f"\n📁 输入文件夹: {folder_path}")
    image_paths = find_all_images(folder_path)
    if not image_paths:
        print(f"❌ 未找到任何支持的图片文件")
        sys.exit(1)
    print(f"🔍 找到 {len(image_paths)} 个图片文件")

    ocr_engine = init_ocr_engine()

    results = []
    for image_path in image_paths:
        result = process_single_image(image_path, folder_path, ocr_engine)
        results.append((image_path, result))

    print("\n" + "=" * 60)
    print("初步处理完成！单个文件结果:")
    excel_count = txt_count = none_count = error_count = 0
    for image_path, res in results:
        msg = res.get('message', '')
        pn = res.get('page_number', '无')
        print(f"📄 {os.path.basename(image_path)} -> {msg} (页码: {pn})")
        if res['type'] == 'excel':
            excel_count += 1
        elif res['type'] == 'txt':
            txt_count += 1
        elif res['type'] == 'none':
            none_count += 1
        else:
            error_count += 1

    print(f"\n📊 初步统计:")
    print(f"   表格文件 (Excel): {excel_count}")
    print(f"   文本文件 (TXT): {txt_count}")
    print(f"   无内容: {none_count}")
    print(f"   错误: {error_count}")
    print("=" * 60)

    # 合并同名文本（原版功能）
    txt_by_stem = defaultdict(list)
    for _, res in results:
        if res.get('type') == 'txt':
            stem = res['stem']
            txt_by_stem[stem].append(res['path'])

    merged_any = False
    for stem, txt_paths in txt_by_stem.items():
        if len(txt_paths) <= 1:
            continue
        merged_path = os.path.join(folder_path, f"{stem}.txt")
        print(f"\n📎 合并 {len(txt_paths)} 个同名文件的文本到: {merged_path}")
        try:
            sorted_paths = sorted(txt_paths, key=lambda p: p.lower())
            with open(merged_path, 'w', encoding='utf-8') as out_f:
                for i, path in enumerate(sorted_paths):
                    with open(path, 'r', encoding='utf-8') as in_f:
                        content = in_f.read()
                    if i > 0:
                        out_f.write("\n\n" + "=" * 60 + "\n")
                        out_f.write(f"# 以下内容来自: {os.path.basename(path)}\n")
                        out_f.write("=" * 60 + "\n\n")
                    out_f.write(content)
            for path in txt_paths:
                os.remove(path)
                print(f"  已删除原文件: {path}")
            txt_count = txt_count - len(txt_paths) + 1
            merged_any = True
        except Exception as e:
            print(f"  合并失败: {e}")
            traceback.print_exc()

    if merged_any:
        print("\n" + "=" * 60)
        print("合并后最终统计:")
        print(f"   表格文件 (Excel): {excel_count}")
        print(f"   文本文件 (TXT): {txt_count}")
        print(f"   无内容: {none_count}")
        print(f"   错误: {error_count}")
        print("=" * 60)
    else:
        print("\n没有需要合并的同名文本文件。")

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print("程序出现未捕获的异常：")
        traceback.print_exc()