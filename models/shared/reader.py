from pypdf import PdfReader

reader = PdfReader("fbla_study_guide.pdf")
text = ""

for page_num in range(538, 607):
    page_text = reader.pages[page_num].extract_text()
    if page_text:
        text += page_text + "\n"

with open("lesson_9.txt", "w", encoding="utf-8") as f:
    f.write(text)
