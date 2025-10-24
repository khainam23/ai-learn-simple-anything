#!/usr/bin/env python3
"""
Hệ thống học từ URL đơn giản
- Crawl nội dung từ URL
- Lọc nội dung xấu
- Tạo vector và lưu vào ChromaDB
- Cập nhật thông tin cho LLM
- Lưu trữ persistent và theo dõi URLs đã học
"""

import os
import re
import json
import asyncio
from typing import List, Dict, Set
from pathlib import Path
from dotenv import load_dotenv
from crawl4ai import AsyncWebCrawler
import chromadb
from sentence_transformers import SentenceTransformer
import cohere

load_dotenv()

class URLLearningSystem:
    def __init__(self, db_path: str = "learned_data"):
        self.db_path = Path(db_path)
        self.db_path.mkdir(exist_ok=True)
        
        self.crawler = AsyncWebCrawler()
        # Persistent ChromaDB storage
        self.chroma_client = chromadb.PersistentClient(path=str(self.db_path / "chroma_db"))
        self.collection = self.chroma_client.get_or_create_collection("learned_content")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.cohere_client = cohere.Client(os.getenv('COHERE_API_KEY'))
        
        # Theo dõi URLs đã học
        self.learned_urls_file = self.db_path / "learned_urls.json"
        self.learned_urls = self._load_learned_urls()
    
    def _load_learned_urls(self) -> Set[str]:
        """Tải danh sách URLs đã học từ file"""
        if self.learned_urls_file.exists():
            try:
                with open(self.learned_urls_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return set(data.get('urls', []))
            except Exception as e:
                print(f"Lỗi khi tải danh sách URLs: {e}")
        return set()
    
    def _save_learned_urls(self):
        """Lưu danh sách URLs đã học vào file"""
        try:
            with open(self.learned_urls_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'urls': sorted(list(self.learned_urls))
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Lỗi khi lưu danh sách URLs: {e}")
    
    def is_url_learned(self, url: str) -> bool:
        """Kiểm tra URL đã được học chưa"""
        return url in self.learned_urls
    
    def get_learned_urls(self) -> List[str]:
        """Lấy danh sách URLs đã học"""
        return sorted(list(self.learned_urls))
    
    def print_learning_pipeline(self):
        """In ra quy trình học đơn giản của hệ thống"""
        pipeline = """
╔════════════════════════════════════════════════════════════╗
║          📚 QUY TRÌNH HỌC TỪ URL - HỆ THỐNG ĐƠN GIẢN     ║
╚════════════════════════════════════════════════════════════╝

┌─ BƯỚC 1: CRAWL NỘI DUNG ─────────────────────────────────┐
│ • Trích xuất HTML từ URL                                  │
│ • Sử dụng thư viện crawl4ai                               │
│ • Kết quả: Nội dung thô từ trang web                      │
└──────────────────────────────────────────────────────────┘
                           ⬇️
┌─ BƯỚC 2: LỌC NỘI DUNG ───────────────────────────────────┐
│ • Loại bỏ HTML tags                                       │
│ • Xóa ký tự đặc biệt và khoảng trắng thừa               │
│ • Kết quả: Text sạch và dễ đọc                           │
└──────────────────────────────────────────────────────────┘
                           ⬇️
┌─ BƯỚC 3: CHIA NHỎ NỘI DUNG (CHUNKING) ────────────────────┐
│ • Chia nội dung thành chunks nhỏ (500 words mỗi chunk)    │
│ • Giúp xử lý nội dung lớn hiệu quả                        │
│ • Kết quả: Danh sách các chunks                           │
└──────────────────────────────────────────────────────────┘
                           ⬇️
┌─ BƯỚC 4: VECTOR HÓA (EMBEDDING) ─────────────────────────┐
│ • Chuyển text thành vector số (embeddings)               │
│ • Sử dụng SentenceTransformer (all-MiniLM-L6-v2)        │
│ • Mỗi chunk trở thành 384-chiều vector                   │
│ • Kết quả: Embeddings chứa ý nghĩa semantic              │
└──────────────────────────────────────────────────────────┘
                           ⬇️
┌─ BƯỚC 5: LƯU VÀO CHROMADB ────────────────────────────────┐
│ • Lưu embeddings + text + metadata vào ChromaDB          │
│ • Metadata: URL nguồn, chunk ID                           │
│ • Lưu persistent trên disk                                │
│ • Kết quả: Dữ liệu sẵn sàng cho tìm kiếm                 │
└──────────────────────────────────────────────────────────┘
                           ⬇️
┌─ BƯỚC 6: GHI NHẬN URL ────────────────────────────────────┐
│ • Lưu URL vào learned_urls.json                           │
│ • Tránh học lại URL lần sau                               │
│ • Kết quả: URL ghi nhận trong danh sách                   │
└──────────────────────────────────────────────────────────┘

═══════════════════════════════════════════════════════════

TRẢ LỜI CÂU HỎI:
  1️⃣ User hỏi một câu hỏi
  2️⃣ Chuyển câu hỏi thành vector (embedding)
  3️⃣ Tìm kiếm trong ChromaDB: câu hỏi giống chunks nào?
  4️⃣ Lấy các chunks liên quan nhất làm context
  5️⃣ Gửi context + câu hỏi tới Cohere AI
  6️⃣ Cohere trả lời dựa trên context

═══════════════════════════════════════════════════════════
        """
        print(pipeline)
    
    async def crawl_url(self, url: str) -> str:
        """Trích xuất nội dung từ URL"""
        try:
            result = await self.crawler.arun(url=url)
            return result.cleaned_html if result.success else ""
        except Exception as e:
            print(f"Lỗi khi crawl URL: {e}")
            return ""
    
    def filter_content(self, content: str) -> str:
        """Lọc nội dung xấu và làm sạch text"""
        # Loại bỏ HTML tags
        content = re.sub(r'<[^>]+>', '', content)
        # Loại bỏ ký tự đặc biệt và khoảng trắng thừa
        content = re.sub(r'\s+', ' ', content).strip()
        # Có thể thêm filter cho nội dung không phù hợp
        return content
    
    def create_and_store_vectors(self, content: str, url: str):
        """Tạo vector và lưu vào ChromaDB"""
        chunks = self.split_content(content)
        
        if not chunks:
            print("Không có nội dung để lưu trữ")
            return
        
        for i, chunk in enumerate(chunks):
            # Tạo embedding
            embedding = self.embedding_model.encode(chunk).tolist()
            
            # Lưu vào ChromaDB
            self.collection.add(
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{"url": url, "chunk_id": i}],
                ids=[f"{url}_{i}"]
            )
        
        # Đánh dấu URL đã học
        self.learned_urls.add(url)
        self._save_learned_urls()
    
    def split_content(self, content: str, chunk_size: int = 500) -> List[str]:
        """Chia nội dung thành các chunks nhỏ"""
        words = content.split()
        chunks = []
        for i in range(0, len(words), chunk_size):
            chunk = ' '.join(words[i:i + chunk_size])
            chunks.append(chunk)
        return chunks
    
    def search_similar_content(self, query: str, n_results: int = 3) -> List[Dict]:
        """Tìm kiếm nội dung tương tự"""
        query_embedding = self.embedding_model.encode(query).tolist()
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        return results
    
    async def learn_from_url(self, url: str, force: bool = False):
        """Quy trình học từ URL
        
        Args:
            url: URL cần học
            force: Nếu True, sẽ học lại ngay cả khi đã học trước đó
        """
        if self.is_url_learned(url) and not force:
            print(f"⚠️  URL này đã được học trước đó: {url}")
            print("💡 Để học lại, hãy nhập: learn! {url}")
            return
        
        print(f"\n📚 {'='*60}")
        print(f"🔄 BẮTĐẦU QUY TRÌNH HỌC TỪ URL")
        print(f"{'='*60}\n")
        
        # 1. Crawl nội dung
        print("📍 BƯỚC 1: CRAWL NỘI DUNG")
        print(f"   • Tương tác với URL: {url}")
        content = await self.crawl_url(url)
        if not content:
            print("   ❌ Không thể trích xuất nội dung từ URL")
            return
        print(f"   ✅ Trích xuất thành công ({len(content)} ký tự)\n")
        
        # 2. Lọc nội dung
        print("📍 BƯỚC 2: LỌC NỘI DUNG")
        print("   • Loại bỏ HTML tags")
        print("   • Xóa ký tự đặc biệt và khoảng trắng thừa")
        filtered_content = self.filter_content(content)
        if not filtered_content:
            print("   ❌ Nội dung rỗng sau khi lọc")
            return
        print(f"   ✅ Lọc thành công ({len(filtered_content)} ký tự)\n")
        
        # 3. Chia nhỏ nội dung
        print("📍 BƯỚC 3: CHIA NHỎ NỘI DUNG (CHUNKING)")
        chunks = self.split_content(filtered_content)
        print(f"   • Kích thước mỗi chunk: 500 words")
        print(f"   ✅ Chia thành {len(chunks)} chunks\n")
        
        # 4. Vector hóa
        print("📍 BƯỚC 4: VECTOR HÓA (EMBEDDING)")
        print("   • Model: SentenceTransformer (all-MiniLM-L6-v2)")
        print("   • Dimension: 384")
        print(f"   • Xử lý {len(chunks)} chunks...")
        
        # 5. Lưu vào ChromaDB
        print("\n📍 BƯỚC 5: LƯU VÀO CHROMADB")
        print("   • Lưu embeddings + text + metadata")
        self.create_and_store_vectors(filtered_content, url)
        print(f"   ✅ Lưu {len(chunks)} chunks vào ChromaDB\n")
        
        # 6. Ghi nhận URL
        print("📍 BƯỚC 6: GHI NHẬN URL")
        print(f"   • Lưu vào learned_urls.json")
        print(f"   ✅ URL đã được ghi nhận\n")
        
        print(f"{'='*60}")
        print(f"✅ HOÀN THÀNH QUY TRÌNH HỌC")
        print(f"{'='*60}\n")
        
        # Thống kê
        total_urls = len(self.learned_urls)
        print(f"📊 THỐNG KÊ:")
        print(f"   • Tổng URLs đã học: {total_urls}")
        print(f"   • URL hiện tại: {url}")
        print(f"   • Chunks từ URL này: {len(chunks)}\n")
    
    def answer_question(self, question: str) -> str:
        """Trả lời câu hỏi dựa trên kiến thức đã học"""
        # Tìm nội dung liên quan
        similar_content = self.search_similar_content(question)
        
        if not similar_content['documents']:
            return "Tôi chưa có thông tin về câu hỏi này."
        
        # Tạo context từ nội dung tìm được
        context = "\n".join(similar_content['documents'][0])
        
        # Sử dụng Cohere để tạo câu trả lời
        try:
            prompt = f"""Bạn là AI assistant. Trả lời câu hỏi dựa trên context được cung cấp.

Context: {context}

Câu hỏi: {question}"""
            
            response = self.cohere_client.chat(
                message=prompt,
                max_tokens=300,
                temperature=0.7
            )
            return response.text.strip()
        except Exception as e:
            return f"Lỗi khi tạo câu trả lời: {e}"

async def main():
    system = URLLearningSystem()
    
    print("=" * 50)
    print("🤖 HỆ THỐNG HỌC TỪ URL")
    print("=" * 50)
    print("\n📖 Các lệnh:")
    print("  • URL: Học từ URL mới (https://...)")
    print("  • learn! URL: Học lại URL (bỏ qua kiểm tra đã học)")
    print("  • list: Xem danh sách URLs đã học")
    print("  • pipeline: Xem quy trình học đơn giản")
    print("  • clear: Xóa tất cả dữ liệu đã học")
    print("  • quit: Thoát chương trình")
    print("  • Câu hỏi: Trả lời dựa trên kiến thức đã học")
    print("=" * 50)
    
    while True:
        user_input = input("\n💬 Nhập lệnh hoặc câu hỏi: ").strip()
        
        if not user_input:
            continue
        
        # Xử lý các lệnh
        if user_input.lower() == 'quit':
            print("👋 Tạm biệt!")
            break
        
        elif user_input.lower() == 'list':
            urls = system.get_learned_urls()
            if urls:
                print(f"\n📚 Đã học {len(urls)} URL:")
                for i, url in enumerate(urls, 1):
                    print(f"  {i}. {url}")
            else:
                print("\n❌ Chưa học từ URL nào")
        
        elif user_input.lower() == 'pipeline':
            system.print_learning_pipeline()
        
        elif user_input.lower() == 'clear':
            confirm = input("⚠️  Bạn chắc chắn muốn xóa tất cả dữ liệu? (yes/no): ").strip().lower()
            if confirm == 'yes':
                system.learned_urls.clear()
                system._save_learned_urls()
                # Xóa ChromaDB
                system.chroma_client.delete_collection("learned_content")
                system.collection = system.chroma_client.get_or_create_collection("learned_content")
                print("✅ Đã xóa tất cả dữ liệu")
            else:
                print("❌ Hủy bỏ")
        
        elif user_input.startswith('learn!'):
            # Học lại URL
            url = user_input[6:].strip()
            if url.startswith(('http://', 'https://')):
                await system.learn_from_url(url, force=True)
            else:
                print("❌ URL không hợp lệ")
        
        elif user_input.startswith(('http://', 'https://')):
            # Học từ URL mới
            await system.learn_from_url(user_input)
        
        else:
            # Trả lời câu hỏi
            if not system.get_learned_urls():
                print("❌ Bạn cần học từ ít nhất một URL trước tiên")
            else:
                answer = system.answer_question(user_input)
                print(f"\n🤖 Trả lời: {answer}")

if __name__ == "__main__":
    asyncio.run(main())