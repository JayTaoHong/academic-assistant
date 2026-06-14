import hashlib
import os
import re

import fitz
from pydantic import Field

from agent.base_agent import Tool
from backend.utils.logger import get_logger

logger = get_logger(__name__)


_CAPTION_RE = re.compile(
    r"^\s*((fig(?:ure)?|table)\s*[\.:]?\s*\d+[a-z]?|[图表]\s*\d+)",
    re.IGNORECASE,
)


class GraphTool(Tool):
    """PDF图表提取工具"""
    
    name: str = "graph_extractor"
    description: str = "从PDF文献中提取图表和说明文字"
    
    file_path: str = Field(..., description="PDF文件路径")
    page_num: int = Field(..., description="页码")
    output_dir: str = Field("./data/figures", description="图表图片输出目录")

    def _caption_lines(self, page) -> list[str]:
        captions = []
        blocks = page.get_text("blocks") or []
        for block in sorted(blocks, key=lambda item: (item[1], item[0])):
            if len(block) < 5:
                continue
            for line in str(block[4]).splitlines():
                text = " ".join(line.split())
                if text and _CAPTION_RE.search(text):
                    captions.append(text)
        return captions

    def _write_image(self, image_bytes: bytes, ext: str, page_no: int, index: int, out_dir: str) -> str:
        digest = hashlib.sha1(image_bytes).hexdigest()[:10]
        safe_ext = re.sub(r"[^a-zA-Z0-9]", "", ext or "png") or "png"
        name = f"page_{page_no}_image_{index}_{digest}.{safe_ext}"
        path = os.path.join(out_dir, name)
        if not os.path.exists(path):
            with open(path, "wb") as image_file:
                image_file.write(image_bytes)
        return path
    
    async def arun(self) -> dict:
        try:
            logger.info(f"从{self.file_path}第{self.page_num}页提取图表")

            if not self.file_path or not os.path.exists(self.file_path):
                return {"error": f"PDF文件不存在: {self.file_path}"}

            doc = fitz.open(self.file_path)
            try:
                page_count = len(doc)
                if page_count == 0:
                    return {"error": "PDF没有可读取页面"}

                if self.page_num and self.page_num > 0:
                    if self.page_num > page_count:
                        return {"error": f"页码超出范围: {self.page_num}/{page_count}"}
                    page_indexes = [self.page_num - 1]
                else:
                    page_indexes = list(range(page_count))

                pdf_stem = os.path.splitext(os.path.basename(self.file_path))[0]
                out_dir = os.path.join(self.output_dir or "./data/figures", pdf_stem)
                os.makedirs(out_dir, exist_ok=True)

                images = []
                captions = []
                rendered_pages = []

                for page_index in page_indexes:
                    page = doc[page_index]
                    page_no = page_index + 1

                    page_captions = self._caption_lines(page)
                    for caption in page_captions:
                        captions.append({"page": page_no, "text": caption})

                    page_images = page.get_images(full=True)
                    for image_index, image_info in enumerate(page_images, 1):
                        xref = image_info[0]
                        extracted = doc.extract_image(xref)
                        image_bytes = extracted.get("image", b"")
                        if not image_bytes:
                            continue

                        image_path = self._write_image(
                            image_bytes,
                            extracted.get("ext", "png"),
                            page_no,
                            image_index,
                            out_dir,
                        )
                        rects = page.get_image_rects(xref)
                        bbox = list(rects[0]) if rects else None
                        images.append({
                            "page": page_no,
                            "image_index": image_index,
                            "path": image_path,
                            "width": extracted.get("width"),
                            "height": extracted.get("height"),
                            "extension": extracted.get("ext", "png"),
                            "bbox": bbox,
                        })

                    if not page_images and page_captions:
                        pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                        render_path = os.path.join(out_dir, f"page_{page_no}_render.png")
                        if not os.path.exists(render_path):
                            pixmap.save(render_path)
                        rendered_pages.append({"page": page_no, "path": render_path})

                message = (
                    f"图表提取完成：图片 {len(images)} 张，"
                    f"整页渲染 {len(rendered_pages)} 张，图注 {len(captions)} 条"
                )
                if not images and not rendered_pages and not captions:
                    message = "未在指定页面发现嵌入图片或可识别图注"

                logger.info(message)
                return {
                    "status": "success",
                    "message": message,
                    "file_path": self.file_path,
                    "page_num": self.page_num,
                    "page_count": page_count,
                    "images": images,
                    "rendered_pages": rendered_pages,
                    "captions": captions,
                    "output_dir": out_dir,
                }
            finally:
                doc.close()
        except Exception as e:
            logger.error(f"图表提取失败: {str(e)}", exc_info=True)
            return {"error": f"图表提取失败: {str(e)}"}
