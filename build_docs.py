import json, copy, os, docx, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

P = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(P, "..", "reports")
os.chdir(P); os.makedirs(OUT, exist_ok=True)
r = json.load(open(f"{P}/results.json")); nb, xg = r["Naive Bayes"], r["XGBoost"]
BERT, XLMR = "bert-base-multilingual-cased", "xlm-roberta-base"
def result(m, task): return json.load(open(f"runs/{m}_{task}_42.json"))
bs, ba, xs, xa = result(BERT, "sentiment"), result(BERT, "aspect"), result(XLMR, "sentiment"), result(XLMR, "aspect")
def cells(s, a): return [f(s["macro_f1"]), f(s["accuracy"]), f(a["macro_f1"]), f(a["micro_f1"])]
def no_storage(m): return sum(v["f1-score"] for k, v in m["per_class"].items() if "avg" not in k and k != "STORAGE") / 9
f = lambda v: f"{v:.3f}".replace(".", ",")
TOPIC = "Hệ thống Phân tích Cảm xúc Khách hàng và Tự động Phân loại Đánh giá Sản phẩm"

# ---- figures
def diagram():
    fig, ax = plt.subplots(figsize=(6.4, 5.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    def box(x, y, t):
        ax.add_patch(FancyBboxPatch((x, y), 3.8, .9, boxstyle="round,pad=0.08", fc="#e8eefc", ec="#1f3fa8"))
        ax.text(x + 1.9, y + .45, t, ha="center", va="center", fontsize=9)
    def arrow(a, b): ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color="#333"))
    L = ["Nguồn dữ liệu được phép", "Thu thập theo lịch\n(GitHub Actions)", "Làm sạch, kiểm tra schema", "Phiên bản dữ liệu (DVC)", "Huấn luyện (GPU) + MLflow", "Cổng chất lượng macro-F1"]
    R = ["Đóng gói Docker", "API FastAPI (Cloud Run)", "Dashboard Streamlit", "Giám sát, phát hiện drift", "Gán nhãn lại"]
    ys = [8.9, 7.3, 5.7, 4.1, 2.5, .9]
    for i, t in enumerate(L):
        box(.3, ys[i], t)
        if i: arrow((2.2, ys[i-1] - .08), (2.2, ys[i] + .98))
    for i, t in enumerate(R):
        box(5.9, ys[5 - i], t)
        if i: arrow((7.8, ys[6 - i] + .98), (7.8, ys[5 - i] - .08))
    arrow((4.2, 1.35), (5.8, 1.35))
    ax.plot([5.82, 5.0, 5.0], [7.75, 7.75, 4.55], color="#333", lw=.8, ls="--"); arrow((5.0, 4.55), (4.2, 4.55))
    fig.tight_layout(); fig.savefig("diagram.png", dpi=200)
def confusion():
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))
    for ax, (n, m) in zip(axes, [("Naive Bayes", nb), ("XGBoost", xg)]):
        c = m["sentiment"]["confusion"]; ax.imshow(c, cmap="Blues"); ax.set_title(n)
        t = ["Tiêu cực", "Trung tính", "Tích cực"]
        ax.set_xticks(range(3), t, fontsize=8); ax.set_yticks(range(3), t, fontsize=8); ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế")
        for i in range(3):
            for j in range(3): ax.text(j, i, c[i][j], ha="center", va="center", color="white" if c[i][j] > 500 else "black")
    fig.tight_layout(); fig.savefig("confusion.png", dpi=180)
diagram(); confusion()

def borders(t):
    b = OxmlElement("w:tblBorders")
    for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
        x = OxmlElement(f"w:{e}"); x.set(qn("w:val"), "single"); x.set(qn("w:sz"), "4"); x.set(qn("w:color"), "808080"); b.append(x)
    look = t._tbl.tblPr.find(qn("w:tblLook"))
    look.addprevious(b) if look is not None else t._tbl.tblPr.append(b)

def set_text(p, text, hl=False):
    """Replace a paragraph's text, keeping the first run's formatting."""
    runs = p._p.findall(".//" + qn("w:r"))
    rpr = next((x.find(qn("w:rPr")) for x in runs if x.find(qn("w:t")) is not None and (x.find(qn("w:t")).text or "").strip()), None)
    rpr = copy.deepcopy(rpr) if rpr is not None else None
    for c in list(p._p):
        if c.tag != qn("w:pPr"): p._p.remove(c)
    run = p.add_run(text)
    if rpr is not None: run._r.insert(0, rpr)
    if hl: run.font.highlight_color = WD_COLOR_INDEX.YELLOW; run.font.color.rgb = RGBColor(0, 0, 0)

# ================= REPORT
d = docx.Document("templates/report.docx")
body = d.element.body
kids = list(body.iterchildren())
paras = {i: docx.text.paragraph.Paragraph(k, d._body) for i, k in enumerate(kids) if k.tag == qn("w:p")}
set_text(d.tables[0].cell(0, 0).paragraphs[0], TOPIC.upper())
for run in d.tables[0].cell(0, 0).paragraphs[0].runs: run.font.color.rgb = RGBColor(0x1F, 0x3F, 0xA8)
set_text(paras[26], "23/12/2026")
set_text(paras[33], "[Tên nhóm]", True)
for i in range(1, 6): set_text(paras[34 + i], f"[Thành viên {i} - MSSV]", True)
for k in kids[83:]:                      # leftover outline skeleton after the table of contents
    if k.tag != qn("w:sectPr"): body.remove(k)

def style(name, size, color="1F3FA8"):
    try: s = d.styles[name]
    except KeyError:
        s = d.styles.add_style(name, 1); s.base_style = d.styles["Normal"]
    s.font.size = Pt(size); s.font.bold = True; s.font.color.rgb = RGBColor.from_string(color)
    s.paragraph_format.space_before = Pt(12); s.paragraph_format.space_after = Pt(6); s.paragraph_format.keep_with_next = True
    return s
for n, size, lvl in [("Heading 1", 15, 0), ("Heading 2", 13, 1)]:
    s = style(n, size)
    o = s.element.get_or_add_pPr()
    if o.find(qn("w:outlineLvl")) is None:
        e = OxmlElement("w:outlineLvl"); e.set(qn("w:val"), str(lvl)); o.append(e)

def H(t, l=2): d.add_paragraph(t, style=f"Heading {l}")
def T(t, hl=False):
    p = d.add_paragraph(); p.paragraph_format.space_after = Pt(6); p.paragraph_format.line_spacing = 1.15
    run = p.add_run(t); run.font.size = Pt(11)
    if hl: run.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p
def B(items):
    for t in items:
        p = T("•  " + t); p.paragraph_format.left_indent = Inches(.35); p.paragraph_format.first_line_indent = Inches(-.18); p.paragraph_format.space_after = Pt(2)
def TB(rows, widths):
    t = d.add_table(rows=len(rows), cols=len(rows[0])); borders(t)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j); c.width = Inches(widths[j]); c.text = str(v)
            for run in c.paragraphs[0].runs: run.font.size = Pt(10); run.bold = i == 0
    for g, wd in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths): g.w = Inches(wd)
    hdr = OxmlElement("w:tblHeader"); t.rows[0]._tr.get_or_add_trPr().append(hdr)
    T("")
def FIG(path, cap, w=5.8):
    d.add_picture(path, width=Inches(w)); d.paragraphs[-1].alignment = 1; d.paragraphs[-1].paragraph_format.keep_with_next = True
    p = T(cap); p.alignment = 1; p.runs[0].italic = True

H("1. Giới thiệu", 1)
H("1.1. Thông tin cơ bản")
TB([["Mục", "Nội dung"], ["Tên đề tài", TOPIC], ["Môn học", "Phát triển hệ thống thông minh"],
    ["Loại dữ liệu", "Văn bản tiếng Việt: đánh giá sản phẩm"],
    ["Sản phẩm bàn giao", "Web app phân tích cảm xúc và chủ đề; pipeline MLOps CI/CD; báo cáo đánh giá mô hình"]], [1.6, 4.6])
T("Trạng thái tại ngày lập: đã hoàn thành khảo sát dữ liệu, tiền xử lý, huấn luyện và so sánh cả 4 mô hình (Naive Bayes, XGBoost, BERT đa ngôn ngữ, XLM-RoBERTa). Pipeline MLOps và web app mới ở mức thiết kế.")
H("1.2. Động lực và Mục tiêu")
T("Người bán trên sàn thương mại điện tử nhận rất nhiều đánh giá, đọc thủ công không kịp và số sao không phản ánh đủ nội dung. Trong tập huấn luyện của dự án, có " f"{r['five_star_negative']} trên {r['stars']['5']} đánh giá 5 sao mang nội dung nghiêng về tiêu cực. Hệ thống cần cho biết khách khen hay chê, và khen chê về điều gì.")
B(["Phân loại cảm xúc 3 lớp: tiêu cực, trung tính, tích cực.",
   "Nhận diện chủ đề (khía cạnh) đa nhãn: màn hình, camera, pin, giá, dịch vụ...",
   "So sánh Naive Bayes, XGBoost + CountVectorizer, XLM-RoBERTa và BERT đa ngôn ngữ (bộ phân loại dựa trên BERT) theo macro-F1.",
   "Xây quy trình MLOps: quản lý phiên bản dữ liệu bằng DVC, CI/CD, triển khai và giám sát."])
H("1.3. Thành viên và Phân công vai trò")
TB([["Thành viên", "Vai trò", "Công việc chính"],
    ["[Thành viên 1]", "Trưởng nhóm, MLOps", "Điều phối, CI/CD, DVC, triển khai"],
    ["[Thành viên 2]", "Kỹ sư dữ liệu", "Thu thập, làm sạch, gán nhãn"],
    ["[Thành viên 3]", "Mô hình học máy", "EDA, Naive Bayes, XGBoost, đánh giá"],
    ["[Thành viên 4]", "Mô hình học sâu", "BERT, XLM-RoBERTa, tối ưu suy luận"],
    ["[Thành viên 5]", "Ứng dụng", "API, dashboard, kiểm thử, tài liệu"]], [1.5, 1.6, 3.1])
H("1.4. Lịch trình và Các mốc quan trọng")
TB([["Tuần", "Công việc", "Mốc kết quả"], ["1", "Chốt phạm vi, đọc điều khoản nguồn dữ liệu", "Đề cương"],
    ["2-3", "Dữ liệu, tiền xử lý, DVC, gán nhãn tập riêng", "Dữ liệu có phiên bản"], ["4", "Naive Bayes, XGBoost", "Mốc cơ sở"],
    ["5-6", "BERT, XLM-RoBERTa", "Bảng so sánh 4 mô hình"], ["7", "API, Docker", "Dịch vụ chạy được"], ["8", "Dashboard", "Web app"],
    ["9", "CI/CD, giám sát", "Pipeline"], ["10", "Phân tích lỗi, hoàn thiện báo cáo", "Báo cáo, demo"]], [.7, 3.6, 1.9])

H("2. Triển khai dự án", 1)
H("2.1. Thu thập dữ liệu")
T("Dữ liệu huấn luyện là UIT-ViSFD (Phan và cộng sự, 2021): 11.122 bình luận về điện thoại thu từ một sàn thương mại điện tử Việt Nam, được gán nhãn thủ công theo 10 khía cạnh và 3 cực cảm xúc. Nhóm tác giả cho phép dùng miễn phí cho nghiên cứu; dùng thương mại phải liên hệ tác giả. Nguồn: github.com/LuongPhan/UIT-ViSFD.")
T("Về thu thập mới: điều khoản dịch vụ Shopee (bản 24/4/2026) cấm thu thập bằng công cụ tự động hoặc thủ công khi chưa được chấp thuận bằng văn bản; Google Places API chỉ trả tối đa 5 đánh giá mỗi địa điểm (theo nguồn bên thứ ba); điều khoản Tiki chưa được kiểm tra. Vì vậy pipeline thiết kế mỗi nguồn là một adapter và chỉ bật nguồn được phép. Tên người mua, ID và số điện thoại không được lưu, nhằm tuân thủ Luật Bảo vệ dữ liệu cá nhân 91/2025/QH15.")
H("2.2. Phương pháp huấn luyện")
T("Nhãn cảm xúc của cả bình luận được suy ra từ nhãn khía cạnh: số khía cạnh tích cực nhiều hơn tiêu cực thì là tích cực, ít hơn thì tiêu cực, bằng nhau thì trung tính. Đây là quy ước của nhóm, không phải nhãn gốc. Bình luận không có khía cạnh nào bị loại khỏi tác vụ cảm xúc. Bài toán khía cạnh dùng 10 bộ phân loại nhị phân (one-vs-rest).")
TB([["Mô hình", "Đầu vào", "Thiết lập", "Trạng thái"],
    ["Multinomial Naive Bayes", "CountVectorizer 1-2 gram", "alpha chọn trên dev; cân bằng lớp cho cảm xúc", "Đã chạy"],
    ["XGBoost", "CountVectorizer 1-2 gram", "độ sâu, số cây chọn trên dev; cân bằng lớp cho cảm xúc", "Đã chạy"],
    ["BERT base đa ngôn ngữ (cased)", "Văn bản đã làm sạch, không tách từ", "lr 2e-5, 3 epoch, 128 token, giữ epoch tốt nhất trên dev; cân bằng lớp cho cảm xúc", "Đã chạy"],
    ["XLM-RoBERTa base", "Văn bản đã làm sạch, không tách từ", "như trên", "Đã chạy"]], [1.6, 1.6, 2.1, .9])
T("PhoBERT hiện yêu cầu tài khoản Hugging Face được cấp quyền nên nhóm dùng BERT đa ngôn ngữ làm đại diện nhóm BERT. Mỗi mô hình transformer mới chạy một seed (42).")
T("Siêu tham số chỉ được chọn trên tập dev; tập test chỉ dùng để chấm mô hình đã chọn. Chỉ số chính là macro-F1 để lớp ít mẫu không bị che khuất.")
H("2.3. Quy trình xử lý hệ thống")
B(["Thu thập đánh giá từ nguồn được phép theo lịch.", "Làm sạch, khử trùng lặp, kiểm tra schema; lưu phiên bản bằng DVC.",
   "Huấn luyện, ghi thí nghiệm vào MLflow.", "Chỉ đưa mô hình mới lên nếu macro-F1 không thấp hơn mô hình đang chạy.",
   "Đóng gói FastAPI bằng Docker, triển khai Cloud Run; dashboard Streamlit gọi API.", "Theo dõi độ trễ, phân bố nhãn và drift; gán nhãn lại mẫu khó."])
H("2.4. Sơ đồ hệ thống")
FIG("diagram.png", "Hình 1. Kiến trúc thiết kế (chưa triển khai)", 5.2)

H("3. Kết quả", 1)
H("3.1. Tiền xử lý dữ liệu")
B(["Chuẩn hóa Unicode NFC, chuyển chữ thường.", "Bỏ đường link và số điện thoại.", "Rút gọn ký tự lặp (\"quáááá\" thành \"quá\"), thay một số từ viết tắt (\"ko\", \"dc\", \"sp\").",
   "Giữ nguyên từ phủ định. Tách từ bằng underthesea cho hai mô hình cơ sở.", f"Từ vựng sau khi vector hóa: {r['vocab']:,} đơn vị (1-2 gram, xuất hiện từ 2 bình luận trở lên).".replace(",", ".", 1)])
H("3.2. Phân tích dữ liệu khám phá (EDA)")
rows = [["Tập", "Số bình luận", "Tiêu cực", "Trung tính", "Tích cực", "Không có khía cạnh"]]
for s in ["Train", "Dev", "Test"]:
    c = r["sentiment"][s]; rows.append([s, r["sizes"][s], c["Negative"], c["Neutral"], c["Positive"], r["no_aspect"][s]])
TB(rows, [.8, 1.1, .9, 1.0, .9, 1.4])
w = r["words"]
T(f"Độ dài sau tách từ: trung vị {w['median']:.0f}, phân vị 95 là {w['p95']:.0f}, dài nhất {w['max']:.0f} đơn vị, nên giới hạn 128 token của mô hình transformer là đủ cho khoảng 98% bình luận train. Lớp trung tính ít (khoảng 11% tập train). Có {r['test_in_train']} bình luận test trùng nguyên văn (sau làm sạch) với train, ảnh hưởng không đáng kể.")
T("Phân bố số sao trong train: " + ", ".join(f"{k} sao: {v}" for k, v in r["stars"].items()) + ".")
FIG(f"{P}/aspects.png", "Hình 2. Số bình luận theo khía cạnh và cảm xúc")
T("STORAGE rất hiếm (91 mẫu) nên kết quả của khía cạnh này kém tin cậy. FEATURES bị chê nhiều hơn khen; PRICE chủ yếu trung tính.")
H("3.3. Xây dựng mô hình")
TB([["Mô hình", "Cảm xúc: macro-F1", "Cảm xúc: accuracy", "Khía cạnh: macro-F1", "Khía cạnh: micro-F1"],
    ["Đoán lớp đa số", "0,227", "0,517", "-", "-"],
    ["Naive Bayes", f(nb["sentiment"]["macro_f1"]), f(nb["sentiment"]["accuracy"]), f(nb["aspect"]["macro_f1"]), f(nb["aspect"]["micro_f1"])],
    ["XGBoost", f(xg["sentiment"]["macro_f1"]), f(xg["sentiment"]["accuracy"]), f(xg["aspect"]["macro_f1"]), f(xg["aspect"]["micro_f1"])],
    ["BERT đa ngôn ngữ", *cells(bs, ba)],
    ["XLM-RoBERTa", *cells(xs, xa)]], [1.6, 1.15, 1.15, 1.15, 1.15])
T(f"Kết quả đo trên tập test. Ở tác vụ cảm xúc, XLM-RoBERTa đứng đầu trên cả hai chỉ số (macro-F1 {f(xs['macro_f1'])}, accuracy {f(xs['accuracy'])}), tiếp theo là BERT đa ngôn ngữ, XGBoost và Naive Bayes.")
T(f"Ở tác vụ khía cạnh, kết luận phụ thuộc chỉ số. XLM-RoBERTa có micro-F1 cao nhất ({f(xa['micro_f1'])}) và đoán đúng toàn bộ 10 khía cạnh ở {f(xa['accuracy'])} số bình luận, so với {f(ba['accuracy'])} (BERT), {f(xg['aspect']['accuracy'])} (XGBoost) và {f(nb['aspect']['accuracy'])} (Naive Bayes). Về macro-F1, XGBoost nhỉnh hơn một chút ({f(xg['aspect']['macro_f1'])} so với {f(xa['macro_f1'])}), do cả hai mô hình transformer có F1 bằng 0 ở STORAGE. Khía cạnh này chỉ có 91 mẫu train và 27 mẫu test. Tính riêng 9 khía cạnh còn lại, macro-F1 là {f(no_storage(xa))} (XLM-RoBERTa), {f(no_storage(ba))} (BERT) và {f(no_storage(xg['aspect']))} (XGBoost); số này chỉ để giải thích, không thay chỉ số chính.")
T(f"Chi phí trên máy 4 nhân CPU, không có GPU: mỗi lần huấn luyện transformer mất khoảng {min(x['train_seconds'] for x in (xs, xa, bs, ba))/60:.0f}-{max(x['train_seconds'] for x in (xs, xa, bs, ba))/60:.0f} phút; dò siêu tham số XGBoost cho cả hai tác vụ khoảng {(xg['sentiment']['search_seconds'] + xg['aspect']['search_seconds'])/60:.0f} phút; Naive Bayes dưới 1 giây. Độ trễ suy luận chưa được đo.")
aspect_models = [nb["aspect"], xg["aspect"], ba, xa]
rows = [["Khía cạnh (F1 trên test)", "Naive Bayes", "XGBoost", "BERT", "XLM-RoBERTa"]] + [[a, *(f(m["per_class"][a]["f1-score"]) for m in aspect_models)] for a in nb["aspect"]["per_class"] if "avg" not in a]
TB(rows, [2.2, 1.0, 1.0, 1.0, 1.1])
H("3.4. Giao diện người dùng")
T("Giao diện chưa được xây dựng. Thiết kế dự kiến trên Streamlit gồm:")
B(["Ô nhập một đánh giá, trả về cảm xúc và các khía cạnh kèm độ tin cậy.", "Tải tệp CSV để phân loại hàng loạt và tải kết quả về.",
   "Biểu đồ tỉ lệ cảm xúc theo thời gian và khía cạnh bị chê nhiều nhất.", "Bộ lọc theo sản phẩm, nguồn và khoảng thời gian."])
H("3.5. Kiểm thử và cải tiến")
T("Đã làm: kiểm tra tự động cho hàm làm sạch và hàm suy nhãn; chọn siêu tham số trên dev; phân tích ma trận nhầm lẫn.")
FIG("confusion.png", "Hình 3. Ma trận nhầm lẫn cảm xúc trên tập test (hai mô hình cơ sở)")
sent_models = [("Naive Bayes", nb["sentiment"]), ("XGBoost", xg["sentiment"]), ("BERT đa ngôn ngữ", bs), ("XLM-RoBERTa", xs)]
TB([["Cảm xúc (F1 trên test)", "Tiêu cực", "Trung tính", "Tích cực"]] + [[n, *(f(m["per_class"][c]["f1-score"]) for c in ("Negative", "Neutral", "Positive"))] for n, m in sent_models], [2.2, 1.3, 1.3, 1.3])
T(f"Lớp trung tính yếu nhất ở cả 4 mô hình; cao nhất là XLM-RoBERTa với F1 {f(xs['per_class']['Neutral']['f1-score'])}. Một phần có thể do quy ước suy nhãn gộp các bình luận khen chê lẫn lộn vào lớp này.")
T("STORAGE là điểm yếu thứ hai: hai mô hình transformer không nhận đúng bình luận nào. Nguyên nhân có thể là quá ít mẫu và hàm mất mát của tác vụ khía cạnh chưa được cân bằng lớp; chưa kiểm chứng.")
T("Giới hạn của phép so sánh: mỗi mô hình transformer chỉ chạy một seed, nên các chênh lệch nhỏ (như BERT và XLM-RoBERTa ở cảm xúc, hay XGBoost và XLM-RoBERTa ở macro-F1 khía cạnh) chưa đủ để khẳng định mô hình nào hơn. Lưới siêu tham số của hai mô hình cơ sở còn hẹp.")
T("Cải tiến tiếp theo:")
B(["Chạy mỗi mô hình transformer 3 seed; thêm PhoBERT khi được cấp quyền truy cập.", "Thêm mẫu, cân bằng lớp hoặc chỉnh ngưỡng quyết định (chọn trên dev) cho STORAGE.", "Phân tích cảm xúc theo từng khía cạnh thay vì một nhãn cho cả bình luận.",
   "Gán nhãn 1.000-2.000 đánh giá ngành hàng khác để đo khả năng tổng quát; tính Cohen's kappa.", "Thêm unit test API, kiểm tra schema và đo độ trễ."])

H("4. Projected Impact", 1)
H("4.1. Accomplishments and Benefits")
B(["Đã có: mã tiền xử lý và huấn luyện chạy lại được, EDA, bảng so sánh 4 mô hình trên 11.122 bình luận.",
   "Kỳ vọng khi hoàn thiện: người bán thấy nhanh vấn đề bị phàn nàn nhiều, giảm công đọc thủ công; nhóm thực hành trọn vòng đời MLOps.",
   "Giới hạn: mô hình mới học từ đánh giá điện thoại, chưa kiểm chứng trên ngành hàng khác."])
H("4.2. Future Improvements")
B(["Mở rộng nhiều ngành hàng.", "Xuất ONNX, lượng tử hóa int8 để giảm độ trễ.", "Phát hiện đánh giá rác, giả mạo.", "Gán nhãn chủ động để giảm công gán."])
H("5. Kết luận", 1)
T(f"Bài toán khả thi trên dữ liệu công khai tiếng Việt. XLM-RoBERTa cho kết quả tốt nhất về cảm xúc (macro-F1 {f(xs['macro_f1'])}) và có micro-F1 khía cạnh cao nhất ({f(xa['micro_f1'])}), nên được đề xuất làm mô hình chính. XGBoost vẫn đáng giữ làm phương án nhẹ: chạy tốt không cần GPU và có macro-F1 khía cạnh cao nhất ({f(xg['aspect']['macro_f1'])}) vì nhận được khía cạnh hiếm STORAGE.")
T("Lớp trung tính và khía cạnh hiếm còn yếu, và kết quả transformer cần được xác nhận bằng nhiều seed. Bước tiếp theo là đo độ trễ, sau đó triển khai pipeline MLOps và web app.")
H("6. Nhận xét của giáo viên", 1)
for _ in range(8): T("." * 130)
H("Tài liệu tham khảo", 2)
B(["Phan, L. L. và cộng sự (2021). SA2SL: From Aspect-Based Sentiment Analysis to Social Listening System for Business Intelligence. KSEM 2021.",
   "Devlin, J. và cộng sự (2019). BERT: Pre-training of Deep Bidirectional Transformers. arxiv.org/abs/1810.04805.",
   "Nguyen, D. Q., Nguyen, A. T. (2020). PhoBERT: Pre-trained language models for Vietnamese. arxiv.org/abs/2003.00744.",
   "Conneau, A. và cộng sự (2020). Unsupervised Cross-lingual Representation Learning at Scale (XLM-R). arxiv.org/abs/1911.02116.",
   "Shopee Việt Nam, Điều khoản dịch vụ, phiên bản 24/4/2026. help.shopee.vn.",
   "Luật Bảo vệ dữ liệu cá nhân số 91/2025/QH15."])
sp = body.find(qn("w:sectPr")); body.remove(sp); body.append(sp)
d.save(f"{OUT}/Báo_cáo_dự_án.docx")

# ================= PLAN
d = docx.Document("templates/plan.docx")
def fill(cell, lines, hl=False):
    ps = cell.paragraphs
    for p in ps[1:]: p._p.getparent().remove(p._p)
    for i, t in enumerate(lines):
        p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        set_text(p, t, hl); p.paragraph_format.space_after = Pt(3); p.alignment = 0
        p.paragraph_format.first_line_indent = 0; p.paragraph_format.left_indent = 0
        run = p.runs[0]; run.font.size = Pt(11); run.font.color.rgb = RGBColor(0, 0, 0); run.italic = False
a, b, c = d.tables
fill(a.cell(1, 1), ["[Tên nhóm]"], True)
fill(a.cell(2, 1), ["Trưởng nhóm: [Thành viên 1 - MSSV]", "Thành viên: [Thành viên 2], [Thành viên 3], [Thành viên 4], [Thành viên 5]"], True)
fill(a.cell(3, 1), [TOPIC])
fill(a.cell(5, 0), ["1. Tự động phân loại cảm xúc (tiêu cực, trung tính, tích cực) và chủ đề/khía cạnh của đánh giá sản phẩm tiếng Việt.",
  "2. So sánh 4 mô hình: Naive Bayes, XGBoost + CountVectorizer, XLM-RoBERTa, BERT đa ngôn ngữ (thay bằng PhoBERT nếu được cấp quyền) theo macro-F1, độ trễ, kích thước.",
  "3. Xây quy trình MLOps: DVC, CI/CD, triển khai serverless, giám sát.", "4. Cung cấp web app có dashboard trực quan."])
fill(a.cell(7, 0), ["Hệ thống thu nhận đánh giá từ nguồn được phép, làm sạch và tiền xử lý tiếng Việt, rồi dự đoán cảm xúc và khía cạnh (màn hình, camera, pin, giá, dịch vụ...). Kết quả hiển thị trên dashboard để người bán biết khách khen chê điều gì. Mô hình được quản lý phiên bản, kiểm tra chất lượng trước khi triển khai và theo dõi sau triển khai."])
fill(a.cell(9, 0), ["Tiền xử lý: chuẩn hóa Unicode, bỏ link và số điện thoại, xử lý viết tắt, tách từ bằng underthesea cho mô hình cơ sở.",
  "Mô hình: CountVectorizer 1-2 gram với Naive Bayes và XGBoost; fine-tune BERT đa ngôn ngữ và XLM-RoBERTa base.",
  "Đánh giá: giữ nguyên split train/dev/test, chọn siêu tham số trên dev, báo cáo macro-F1, F1 từng lớp, ma trận nhầm lẫn.",
  "Hệ thống: DVC, MLflow, GitHub Actions, FastAPI + Docker trên Cloud Run, dashboard Streamlit, giám sát drift."])
fill(b.cell(1, 0), ["Bộ chính: UIT-ViSFD, 11.122 bình luận điện thoại đã gán nhãn 10 khía cạnh và 3 cực cảm xúc (train 7.786, dev 1.112, test 2.224); miễn phí cho mục đích nghiên cứu.",
  "Bộ bổ sung: 1.000-2.000 đánh giá ngành hàng khác do nhóm gán nhãn (2 người cùng gán 200-300 mẫu, tính Cohen's kappa).",
  "Thu thập: chỉ từ nguồn được phép (API chính thức, shop của nhóm, trang giả lập). Shopee cấm thu thập khi chưa được chấp thuận bằng văn bản.",
  "Không lưu thông tin định danh người mua."])
fill(b.cell(3, 0), ["1. Web app phân tích cảm xúc và chủ đề: nhập một câu hoặc tải CSV, xem dashboard.",
  "2. Pipeline MLOps CI/CD: dữ liệu có phiên bản, huấn luyện lại được, tự động kiểm thử và triển khai.",
  "3. Báo cáo đánh giá so sánh 4 mô hình.", "4. Mã nguồn và hướng dẫn cài đặt.",
  f"Kết quả hiện có (macro-F1, cảm xúc / khía cạnh): Naive Bayes {f(nb['sentiment']['macro_f1'])} / {f(nb['aspect']['macro_f1'])}; XGBoost {f(xg['sentiment']['macro_f1'])} / {f(xg['aspect']['macro_f1'])}; BERT {f(bs['macro_f1'])} / {f(ba['macro_f1'])}; XLM-RoBERTa {f(xs['macro_f1'])} / {f(xa['macro_f1'])}. Mục tiêu tiếp theo: cải thiện lớp trung tính và khía cạnh hiếm."])
fill(b.cell(5, 0), ["Thành viên 1 (Trưởng nhóm, MLOps): điều phối, CI/CD, DVC, triển khai.", "Thành viên 2 (Dữ liệu): thu thập, làm sạch, gán nhãn.",
  "Thành viên 3 (Học máy): EDA, Naive Bayes, XGBoost, đánh giá.", "Thành viên 4 (Học sâu): BERT, XLM-RoBERTa, tối ưu suy luận.",
  "Thành viên 5 (Ứng dụng): API, dashboard, kiểm thử, tài liệu."])
fill(c.cell(1, 0), ["Thời gian dự kiến: 10 tuần.", "Tuần 1: chốt phạm vi, đề cương.", "Tuần 2-3: dữ liệu, tiền xử lý, DVC, gán nhãn.",
  "Tuần 4: Naive Bayes, XGBoost.", "Tuần 5-6: BERT, XLM-RoBERTa, bảng so sánh.", "Tuần 7: API, Docker.", "Tuần 8: dashboard.",
  "Tuần 9: CI/CD, giám sát.", "Tuần 10: phân tích lỗi, báo cáo, demo."])
d.save(f"{OUT}/Kế_hoạch.docx")
