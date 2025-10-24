# Hệ thống học từ URL

Một dự án đơn giản cho phép AI học thông tin từ các URL và trả lời câu hỏi dựa trên kiến thức đã học.

## Tính năng

1. **Crawl nội dung**: Sử dụng crawl4ai để trích xuất thông tin từ URL
2. **Lọc nội dung**: Làm sạch và lọc nội dung xấu
3. **Vector hóa**: Tạo vector embedding và lưu vào ChromaDB
4. **Trả lời câu hỏi**: Sử dụng LLM để trả lời dựa trên kiến thức đã học

## Cài đặt

1. Tạo virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Cài đặt dependencies:
```bash
pip install -r requirements.txt
```

3. Tạo file .env từ .env.example và thêm Cohere API key:
```bash
copy .env.example .env
```

Lấy API key miễn phí tại: https://dashboard.cohere.ai/api-keys

## Sử dụng

Chạy chương trình:
```bash
python main.py
```

- Nhập URL để AI học thông tin từ trang web đó
- Nhập câu hỏi để AI trả lời dựa trên kiến thức đã học
- Nhập 'quit' để thoát

## Ví dụ

```
Nhập URL để học hoặc câu hỏi: https://example.com/article
Đang học từ URL: https://example.com/article
Đã học xong từ URL: https://example.com/article

Nhập URL để học hoặc câu hỏi: Nội dung chính của bài viết là gì?
Trả lời: [AI sẽ trả lời dựa trên nội dung đã học]
```