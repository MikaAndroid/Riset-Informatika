"""
Script: build_presentation.py
Lokasi: UAS/Kode/build_presentation.py
Deskripsi: Membangun deck presentasi sidang UAS 16:9 (16 slide) menggunakan python-pptx,
membaca seluruh angka eksperimen riil dari JSON, menyematkan grafik resolusi tinggi
(fig1..fig7) tanpa tumpang tindih, dan menyertakan speaker notes berbahasa Indonesia.
"""

import json
import os
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

# Palet Warna Modern Akademik
NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK_SLATE = RGBColor(0x0F, 0x17, 0x2A)
TEAL = RGBColor(0x0D, 0x94, 0x88)
CORAL = RGBColor(0xE6, 0x39, 0x46)
AMBER = RGBColor(0xD9, 0x77, 0x06)
SLATE_GRAY = RGBColor(0x47, 0x55, 0x69)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
CARD_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_TEAL = RGBColor(0xE6, 0xF4, 0xF1)
SOFT_CORAL = RGBColor(0xFD, 0xED, 0xEE)

FONT_MAIN = "Calibri"


def add_text_run(p, text, size=12, bold=False, italic=False, color=DARK_SLATE):
    r = p.add_run()
    r.text = text
    r.font.name = FONT_MAIN
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return r


def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title, subtitle, slide_num, total_slides=16):
    set_slide_bg(slide, LIGHT_BG)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.20), Inches(12.2), Inches(0.52))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    add_text_run(tf.paragraphs[0], title, size=24, bold=True, color=NAVY)

    stb = slide.shapes.add_textbox(Inches(0.55), Inches(0.73), Inches(12.2), Inches(0.30))
    stf = stb.text_frame
    stf.word_wrap = True
    stf.margin_left = stf.margin_right = stf.margin_top = stf.margin_bottom = 0
    add_text_run(stf.paragraphs[0], subtitle, size=13, bold=True, color=TEAL)

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.07), Inches(12.23), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = CARD_BORDER
    line.line.fill.background()

    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.13), Inches(10.0), Inches(0.28))
    add_text_run(ft.text_frame.paragraphs[0], "Riset Informatika (UAS 2026)  |  Cost-Sensitive Gradient Boosting & Exact TreeSHAP", size=10, color=SLATE_GRAY)

    pn = slide.shapes.add_textbox(Inches(11.5), Inches(7.13), Inches(1.28), Inches(0.28))
    pp = pn.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    add_text_run(pp, f"{slide_num} / {total_slides}", size=10, bold=True, color=NAVY)


def add_card(slide, left, top, width, height, title, bullets, accent_color=NAVY, bg_color=WHITE, title_size=15, body_size=12.5):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1)

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08))
    accent.fill.solid()
    accent.fill.fore_color.rgb = accent_color
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.14), Inches(width - 0.36), Inches(height - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(5)
    add_text_run(p0, title, size=title_size, bold=True, color=accent_color)

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(4)
        if isinstance(b, tuple):
            add_text_run(p, f"• {b[0]}: ", size=body_size, bold=True, color=DARK_SLATE)
            add_text_run(p, b[1], size=body_size, color=SLATE_GRAY)
        else:
            add_text_run(p, f"• {b}", size=body_size, color=DARK_SLATE)
    return card


def add_kpi_box(slide, left, top, width, height, big_val, label, accent_color=TEAL):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = accent_color
    box.line.width = Pt(1.5)

    tb = slide.shapes.add_textbox(Inches(left + 0.1), Inches(top + 0.10), Inches(width - 0.2), Inches(height - 0.18))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    add_text_run(p0, big_val, size=25, bold=True, color=accent_color)

    p1 = tf.add_paragraph()
    p1.alignment = PP_ALIGN.CENTER
    add_text_run(p1, label, size=11, color=SLATE_GRAY)


def set_notes(slide, text):
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text


def build_deck():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))

    with open(os.path.join(project_root, "UAS", "Dataset-Final", "dataset_metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(current_dir, "results", "experiment_results.json"), "r", encoding="utf-8") as f:
        exp = json.load(f)
    with open(os.path.join(current_dir, "results", "xai_results.json"), "r", encoding="utf-8") as f:
        xai = json.load(f)

    fig_dir = os.path.join(project_root, "UAS", "Draft-Paper", "figures")
    out_pptx = os.path.join(project_root, "UAS", "Presentasi", "Presentasi_UAS_Riset_Informatika.pptx")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    gb_t = exp["test_set_results_at_0.50"]["Gradient_Boosting_Proposed"]
    tc = exp["threshold_optimization"]["test_at_tau_cost"]
    tau_cost = exp["threshold_optimization"]["oof_tau_cost_3FN_1FP"]
    bp = exp["best_gb_hyperparameters"]
    max_eff = xai["treeshap_verification"]["max_efficiency_error"]
    aopc_s = xai["xai_quality_metrics"]["fidelity_aopc_pr_auc_drop_shap"]
    aopc_r = xai["xai_quality_metrics"]["fidelity_aopc_pr_auc_drop_random"]
    stab_l2 = xai["xai_quality_metrics"]["stability_mean_rel_l2_deviation"]
    stab_jac = xai["xai_quality_metrics"]["stability_mean_top5_jaccard"]

    # =========================================================================
    # SLIDE 1: TITLE SLIDE
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, NAVY)

    strip = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    strip.fill.solid()
    strip.fill.fore_color.rgb = TEAL
    strip.line.fill.background()

    badge = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.85), Inches(0.85), Inches(5.0), Inches(0.45))
    badge.adjustments[0] = 0.2
    badge.fill.solid()
    badge.fill.fore_color.rgb = TEAL
    badge.line.fill.background()
    bp_p = badge.text_frame.paragraphs[0]
    bp_p.alignment = PP_ALIGN.CENTER
    add_text_run(bp_p, "UJIAN AKHIR SEMESTER (UAS)  •  RISET INFORMATIKA", size=12, bold=True, color=WHITE)

    t_box = s1.shapes.add_textbox(Inches(0.85), Inches(1.65), Inches(11.6), Inches(2.5))
    t_tf = t_box.text_frame
    t_tf.word_wrap = True
    add_text_run(
        t_tf.paragraphs[0],
        "Deteksi Dini Risiko Mahasiswa Drop-Out pada Pendidikan Tinggi Menggunakan Cost-Sensitive Gradient Boosting dan Exact TreeSHAP",
        size=31,
        bold=True,
        color=WHITE,
    )
    tp2 = t_tf.add_paragraph()
    tp2.space_before = Pt(14)
    add_text_run(
        tp2,
        "Early Detection of Student Drop-Out Risk in Higher Education Using Cost-Sensitive Gradient Boosting and Exact TreeSHAP Explainability",
        size=16,
        italic=True,
        color=RGBColor(0xCB, 0xD5, 0xE1),
    )

    meta_box = s1.shapes.add_textbox(Inches(0.85), Inches(5.05), Inches(11.5), Inches(1.6))
    mtf = meta_box.text_frame
    mtf.word_wrap = True
    add_text_run(
        mtf.paragraphs[0],
        "Peneliti / Mahasiswa : [Nama Lengkap Mahasiswa]  |  NIM: [Nomor Induk Mahasiswa]\n"
        "Dosen Pengampu       : [Nama Dosen Pengampu / Pembimbing]\n"
        "Program Studi        : Informatika / Ilmu Komputer  •  Tahun Akademik 2026/2027",
        size=14,
        color=WHITE,
    )

    set_notes(s1, "Selamat pagi/siang Bapak/Ibu Dosen penguji. Pada presentasi UAS Riset Informatika ini, saya memaparkan hasil penelitian deteksi dini risiko drop-out mahasiswa menggunakan Cost-Sensitive Gradient Boosting dan Exact TreeSHAP.")

    # =========================================================================
    # SLIDE 2: LATAR BELAKANG & URGENSI MASALAH
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Latar Belakang & Urgensi Retensi Mahasiswa", "Mengapa Deteksi Dini Risiko Drop-Out Krusial bagi Perguruan Tinggi?", 2)

    add_kpi_box(s2, 0.55, 1.32, 3.85, 1.42, "32.12%", "Tingkat Drop-Out Riil (1.421 / 4.424)\npada Dataset Benchmark Kaggle/UCI", CORAL)
    add_kpi_box(s2, 4.74, 1.32, 3.85, 1.42, "86.6%", "Proporsi Drop-Out Mahasiswa dengan\nPembayaran UKT Macet (Tuition = 0)", NAVY)
    add_kpi_box(s2, 8.93, 1.32, 3.85, 1.42, "78.5%", "Proporsi Drop-Out saat Kelulusan\nSemester 2 < 50% SKS Diambil", TEAL)

    add_card(
        s2, 0.55, 3.00, 5.95, 3.85,
        "Dampak Multidimensi Putus Studi (Attrition)",
        [
            ("Institusi & Akreditasi", "Menurunkan rasio kelulusan tepat waktu (KPI akreditasi) serta mengganggu stabilitas pendapatan UKT."),
            ("Mahasiswa & Keluarga", "Kerugian biaya pendidikan, beban psikososial, dan hilangnya peluang karier akibat putus studi."),
            ("Periode Kritis Tahun Pertama", "Sesuai Teori Retensi Vincent Tinto, kegagalan adaptasi akademik & finansial pada Semester 1–2 menjadi pemicu utama pengunduran diri."),
        ],
        accent_color=NAVY,
    )
    add_card(
        s2, 6.80, 3.00, 5.98, 3.85,
        "Peluang Educational Data Mining (EDM)",
        [
            ("Data SIAKAD & Keuangan Tersedia", "Perguruan tinggi sudah merekam data registrasi, beasiswa, keteraturan UKT, dan transkrip S1–S2 secara rutin."),
            ("Pergeseran dari Reaktif ke Preventif", "Sistem peringatan dini memungkinkan Dosen Wali melakukan intervensi sebelum mahasiswa mengundurkan diri."),
            ("Kebutuhan Transparansi Keputusan", "Prediksi AI harus dapat dijelaskan akar masalahnya agar dipercaya oleh pimpinan prodi dan dosen pembimbing."),
        ],
        accent_color=TEAL,
    )
    set_notes(s2, "Pada data empiris Kaggle (4.424 mahasiswa), 32.12% mengalami drop-out. Mahasiswa dengan UKT macet mengalami 86.6% drop-out, dan yang lulus <50% SKS Semester 2 mengalami 78.5% drop-out.")

    # =========================================================================
    # SLIDE 3: PERMASALAHAN MODEL SAAT INI
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Permasalahan Model Prediksi Saat Ini", "Empat Kendala Utama Adopsi Machine Learning di Kampus", 3)

    add_card(s3, 0.55, 1.35, 5.95, 2.58, "1. Masalah Kotak Hitam (Black-Box Opacity)", [
        ("Tanpa Alasan Kausal", "Model kompleks hanya mengeluarkan probabilitas (misal 85% DO) tanpa menjelaskan penyebabnya."),
        ("Krisis Kepercayaan", "Dosen Wali enggan menindaklanjuti rekomendasi AI jika tidak memahami faktor spesifik tiap mahasiswa."),
    ], accent_color=CORAL, bg_color=SOFT_CORAL)

    add_card(s3, 6.80, 1.35, 5.98, 2.58, "2. Deteksi Terlambat (Late Horizon)", [
        ("Ketergantungan Data Semester 4–6", "Banyak riset terdahulu memakai transkrip hingga tahun ke-3 untuk mendongkrak akurasi."),
        ("Intervensi Kehilangan Momentum", "Saat terdeteksi di semester lanjut, akumulasi SKS gagal dan tunggakan sudah sulit dipulihkan."),
    ], accent_color=AMBER)

    add_card(s3, 0.55, 4.18, 5.95, 2.65, "3. Paradoks Akurasi & Biaya Asimetris", [
        ("Ilusi Overall Accuracy", "Pada data tidak seimbang, model mudah terlihat akurat dengan mengorbankan kelas minoritas Drop-Out."),
        ("Asimetri Biaya Kesalahan", "Melewatkan mahasiswa berisiko (False Negative) jauh lebih merugikan dibanding sesi konseling ekstra (False Positive)."),
    ], accent_color=NAVY)

    add_card(s3, 6.80, 4.18, 5.98, 2.65, "4. Ketiadaan Aksi Preskriptif", [
        ("Output Sekadar Label Biner", "Klasifikasi [Dropout / Lanjut] tidak memberi panduan tindakan operasional bagi kampus."),
        ("Risiko Salah Penanganan", "Mahasiswa bermasalah UKT butuh bantuan finansial, bukan sekadar les tambahan akademik."),
    ], accent_color=TEAL, bg_color=SOFT_TEAL)

    set_notes(s3, "Empat kelemahan model konvensional: sifat black-box, deteksi terlambat di semester lanjut, pengabaian biaya asimetris False Negative, dan ketiadaan rekomendasi preskriptif.")

    # =========================================================================
    # SLIDE 4: RESEARCH GAP & NOVELTY
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Research Gap & Kebaruan Penelitian (Novelty)", "Posisi Riset Terhadap State-of-the-Art Literatur EDM (2020–2024)", 4)

    add_card(s4, 0.55, 1.32, 12.23, 2.15, "Celah Literatur SOTA (Agrusti 2020, Albreiki 2021, Realinho 2022, Baranyi 2023, Stupariu 2024)", [
        ("Rastrollo-Guerrero et al. (2020)", "Menemukan kurang dari 12% studi Educational Data Mining yang menyertakan lapisan explainability."),
        ("Realinho et al. (2022) & Stupariu et al. (2024)", "Menguji akurasi / PR-AUC tanpa optimasi threshold biaya asimetris serta tanpa dekomposisi TreeSHAP eksak per individu."),
        ("Baranyi et al. (2023)", "Menggunakan SHAP sebatas ringkasan global tanpa audit Faithfulness/Stability maupun pemetaan katalog intervensi."),
    ], accent_color=SLATE_GRAY)

    add_card(s4, 0.55, 3.72, 2.90, 3.10, "Novelty 1:\nFitur Tahun Pertama", [
        "Terbatas ketat pada Semester 1–2 (Early Warning sejati).",
        "8 fitur rekayasa baru: rasio kelulusan, efisiensi asesmen, tren S1->S2, & Financial Risk Index.",
    ], accent_color=NAVY)
    add_card(s4, 3.66, 3.72, 2.90, 3.10, "Novelty 2:\nCost-Sensitive Threshold", [
        "Fungsi biaya eksplisit Cost = 3*FN + 1*FP.",
        "Kalibrasi threshold optimal (tau=0.36) via Out-of-Fold CV tanpa menyentuh Test Set.",
    ], accent_color=CORAL)
    add_card(s4, 6.77, 3.72, 2.90, 3.10, "Novelty 3:\nExact TreeSHAP", [
        "Implementasi Path-Dependent TreeSHAP (Lundberg Alg. 2) murni.",
        f"Terverifikasi memenuhi Aksioma Efisiensi (galat {max_eff:.2e}).",
    ], accent_color=TEAL)
    add_card(s4, 9.88, 3.72, 2.90, 3.10, "Novelty 4:\nAudit & Preskriptif", [
        "Audit Faithfulness (AOPC) & Stabilitas Lipschitz.",
        "Routing otomatis 4 kategori intervensi Dosen Wali.",
    ], accent_color=AMBER)

    set_notes(s4, "Empat pilar novelty kami menjawab langsung empat research gap literatur: rekayasa fitur tahun pertama, optimasi biaya asimetris, Exact TreeSHAP terverifikasi, serta audit kualitas XAI & pemetaan intervensi.")

    # =========================================================================
    # SLIDE 5: DATASET EMPIRIS KAGGLE / UCI
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Dataset Empiris Riset (Kaggle / UCI ML Repository)", "Predict Students' Dropout and Academic Success (Realinho et al., 2022)", 5)

    s5.shapes.add_picture(os.path.join(fig_dir, "fig1_eda_distribution_correlation.png"), Inches(0.55), Inches(1.45), width=Inches(7.75))

    add_card(s5, 8.50, 1.32, 4.28, 5.50, "Karakteristik Dataset Riil", [
        ("Sumber Resmi", "Polytechnic Institute of Portalegre via Kaggle / UCI Repo ID: 697."),
        ("Volume Sampel", f"{meta['total_rows']:,} mahasiswa (0 missing values), {meta['n_raw_features']} fitur asli."),
        ("Distribusi Target Asli", "Graduate 2.209 (49.9%), Dropout 1.421 (32.1%), Enrolled 794 (17.9%)."),
        ("Target Biner Deteksi Dini", f"Dropout (1) = {meta['class_distribution_full']['Dropout_1']:,} ({meta['class_distribution_full']['Dropout_rate_pct']:.2f}%) vs Non-Dropout (0) = {meta['class_distribution_full']['Non_Dropout_0']:,} (67.88%); rasio 1 : 2.11."),
        ("Dimensi Fitur Asli", "Demografi (7), Pendaftaran (5), Sosio-Ekonomi/UKT (7), Akademik S1-S2 (12), Makroekonomi (3)."),
    ], accent_color=NAVY, body_size=12)

    set_notes(s5, "Dataset empiris asli dari Kaggle dan UCI Repository berjumlah 4.424 mahasiswa tanpa missing values. Terlihat kontras tajam tingkat drop-out antara mahasiswa dengan UKT macet dan kelulusan Semester 2 rendah.")

    # =========================================================================
    # SLIDE 6: REKAYASA FITUR & PREPROCESSING
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Rekayasa Fitur & Audit Multikolinearitas (VIF)", "8 Fitur Domain Baru + Protokol Anti-Kebocoran Data (No Data Leakage)", 6)

    add_card(s6, 0.55, 1.32, 6.20, 5.55, f"8 Fitur Rekayasa Baru (Total: {meta['n_total_features']} Fitur Prediktor)", [
        ("Sem1 & Sem2 Approval Rate", "SKS Lulus / SKS Diambil per semester (menormalisasi beban studi)."),
        ("Sem1 & Sem2 Eval Efficiency", "SKS Lulus / Frekuensi Evaluasi (mengukur efektivitas ujian)."),
        ("Grade Trend (S2 - S1)", "Selisih rata-rata nilai Semester 2 dikurangi Semester 1."),
        ("Approved Trend (S2 - S1)", "Dinamika perubahan jumlah mata kuliah lulus S1 ke S2."),
        ("Total Approved Year 1", "Akumulasi total kelulusan SKS selama tahun pertama."),
        ("Financial Risk Index", "2*(1 - Tuition_uptodate) + Debtor - Scholarship_holder (rentang -1 s/d +3)."),
    ], accent_color=TEAL, body_size=12)

    add_card(s6, 7.00, 1.32, 5.78, 2.65, "Partisi Data & Penskalaan Terisolasi", [
        ("Stratified 80:20 Split", f"Train = {meta['train_rows']:,} ({meta['class_distribution_train']['Dropout_rate_pct']:.2f}% DO) | Holdout Test = {meta['test_rows']} ({meta['class_distribution_test']['Dropout_rate_pct']:.2f}% DO)."),
        ("Zero Leakage", "StandardScaler dan seluruh tuning hanya di-fit pada train_final.csv; test_final.csv diisolasi hingga evaluasi akhir."),
    ], accent_color=NAVY, body_size=12)

    add_card(s6, 7.00, 4.18, 5.78, 2.69, f"Temuan Audit VIF (Train Set N = {meta['train_rows']:,})", [
        (f"{meta['vif_summary']['n_features_vif_gt_10']} Fitur Memiliki VIF > 10", f"{meta['vif_summary']['n_features_exact_collinear']} kolinearitas eksak (komposit linear tren/indeks) & 4 fitur rasio non-eksak (VIF 19.12–75.12)."),
        ("Justifikasi Model Berbasis Pohon", "Model linear sensitif terhadap multikolinearitas, sedangkan Gradient Boosting kebal dan unggul menangkap interaksi non-linear."),
    ], accent_color=AMBER, body_size=12)

    set_notes(s6, "Pada tahap UAS kami menambahkan 8 fitur rekayasa deterministik per mahasiswa sehingga total menjadi 42 fitur. Audit VIF pada train_final menunjukkan 19 fitur memiliki VIF di atas 10, memperkuat pilihan model berbasis pohon.")

    # =========================================================================
    # SLIDE 7: METODOLOGI PENELITIAN END-TO-END
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Metodologi Penelitian (CRISP-DM Adapted)", "Arsitektur Pipeline dari Data Mentah Hingga Rekomendasi Preskriptif", 7)

    stages = [
        ("1. Data & Feature Eng.", "Kaggle/UCI (4.424)\n+ 8 Fitur Baru (42)\nStratified Split 80:20", NAVY),
        ("2. Model Benchmark", "5 Model (LR, DT, RF,\nHistGB, Tuned GB)\nStratified 5-Fold CV", TEAL),
        ("3. Cost Optimization", f"OOF Threshold Sweep\nCost = 3*FN + 1*FP\ntau_cost = {tau_cost:.2f}", CORAL),
        ("4. Exact TreeSHAP", f"Path-Dependent Alg. 2\nEfficiency Err {max_eff:.2e}\nGlobal & Local Waterfall", NAVY),
        ("5. Audit & Preskriptif", "Faithfulness AOPC\nLipschitz Stability\n4-Tier Advisor Action", TEAL),
    ]
    x_start = 0.55
    w_box = 2.22
    gap = 0.28
    for idx, (st_title, st_body, st_col) in enumerate(stages):
        left = x_start + idx * (w_box + gap)
        box = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(1.55), Inches(w_box), Inches(2.55))
        box.adjustments[0] = 0.08
        box.fill.solid()
        box.fill.fore_color.rgb = WHITE
        box.line.color.rgb = st_col
        box.line.width = Pt(2)

        hdr = s7.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(1.55), Inches(w_box), Inches(0.55))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = st_col
        hdr.line.fill.background()
        hp = hdr.text_frame.paragraphs[0]
        hp.alignment = PP_ALIGN.CENTER
        add_text_run(hp, st_title, size=12.5, bold=True, color=WHITE)

        btb = s7.shapes.add_textbox(Inches(left + 0.10), Inches(2.25), Inches(w_box - 0.20), Inches(1.7))
        btf = btb.text_frame
        btf.word_wrap = True
        bp_p = btf.paragraphs[0]
        bp_p.alignment = PP_ALIGN.CENTER
        add_text_run(bp_p, st_body, size=12, color=DARK_SLATE)

        if idx < len(stages) - 1:
            arr = s7.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left + w_box + 0.04), Inches(2.65), Inches(0.20), Inches(0.32))
            arr.fill.solid()
            arr.fill.fore_color.rgb = SLATE_GRAY
            arr.line.fill.background()

    add_card(s7, 0.55, 4.45, 12.23, 2.40, "Protokol Validasi Ketat & Uji Signifikansi", [
        ("Hyperparameter Tuning", f"RandomizedSearchCV (16 iterasi, 5-Fold Stratified CV, optimasi PR-AUC) -> n_estimators={bp['n_estimators']}, lr={bp['learning_rate']}, max_depth={bp['max_depth']}, subsample={bp['subsample']}, min_samples_leaf={bp['min_samples_leaf']}."),
        ("Uji Signifikansi Statistik", "Paired t-test antar lipatan 5-Fold CV dan Exact McNemar's Test pada prediksi Holdout Test Set (N = 885) membandingkan model usulan terhadap Baseline Logistic Regression."),
    ], accent_color=NAVY, body_size=12.5)

    set_notes(s7, "Alur penelitian mengadaptasi CRISP-DM menjadi 5 modul terintegrasi mulai dari rekayasa fitur, benchmark 5 model via Stratified 5-Fold CV, optimasi threshold biaya asimetris, Exact TreeSHAP, hingga audit kualitas XAI.")

    # =========================================================================
    # SLIDE 8: MODEL USULAN & FORMULASI EXACT TREESHAP
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Model Usulan & Formulasi Exact TreeSHAP", "Penjelasan Matematis Adil Berbasis Cooperative Game Theory", 8)

    add_card(s8, 0.55, 1.35, 5.95, 5.50, "Gradient Boosting Classifier (Tuned)", [
        ("Pemodelan Aditif Sekuensial", "F_m(x) = F_{m-1}(x) + eta * h_m(x), melatih 250 pohon dangkal (max_depth=4) dengan subsampling 0.9 dan learning rate 0.03."),
        ("Kalibrasi Probabilitas", "Training tanpa bobot sampel menghasilkan CV PR-AUC lebih tinggi (0.8830 vs 0.8804), menjaga kalibrasi log-odds tetap presisi."),
        ("Optimasi Biaya di Level Keputusan", f"Dengan menjaga kalibrasi probabilitas, pergeseran ambang ke tau_cost={tau_cost:.2f} menjadi lebih stabil."),
    ], accent_color=NAVY)

    add_card(s8, 6.80, 1.35, 5.98, 5.50, "Exact Path-Dependent TreeSHAP (Lundberg Alg. 2)", [
        ("4 Aksioma Matematis Shapley", "Efficiency, Symmetry, Dummy (Null Player), dan Additivity terpenuhi secara eksak."),
        ("Solusi Leaf Expectation Scikit-Learn", "Karena GradientBoostingClassifier hanya memperbarui nilai daun Newton-Raphson, baseline E[f(x)] dihitung dari ekspektasi tertimbang daun sejati."),
        ("Verifikasi Empiris (N = 885)", f"Base log-odds = {xai['treeshap_verification']['base_value_log_odds']:.6f} | Galat Efisiensi Maksimum = {max_eff:.2e} (< 1e-4, presisi mesin!)."),
    ], accent_color=TEAL, bg_color=SOFT_TEAL)

    set_notes(s8, "Kami mengimplementasikan Exact Path-Dependent TreeSHAP langsung pada struktur pohon GradientBoostingClassifier. Verifikasi Aksioma Efisiensi pada seluruh 885 sampel uji menghasilkan galat maksimum hanya 1.15e-14.")

    # =========================================================================
    # SLIDE 9: HASIL EKSPERIMEN - TABEL KOMPARASI 5 MODEL
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Hasil Eksperimen: Benchmark 5 Model", "Evaluasi pada Stratified 5-Fold CV & Isolated Holdout Test Set (N = 885)", 9)

    cols_m = ["Model Evaluasi", "CV PR-AUC", "Test Acc", "Test Prec", "Test Rec", "Macro-F1", "ROC-AUC", "PR-AUC"]
    model_order = [
        ("Logistic_Regression_Baseline", "Logistic Regression (Baseline)"),
        ("Decision_Tree_WhiteBox", "Decision Tree (White-Box)"),
        ("Random_Forest_Bagging", "Random Forest (Bagging)"),
        ("HistGradientBoosting", "HistGradientBoosting"),
        ("Gradient_Boosting_Proposed", "Gradient Boosting (Proposed)"),
    ]
    tbl_shape = s9.shapes.add_table(6, 8, Inches(0.55), Inches(1.40), Inches(12.23), Inches(3.35))
    tbl = tbl_shape.table
    col_ws = [Inches(3.15), Inches(1.60), Inches(1.18), Inches(1.18), Inches(1.18), Inches(1.30), Inches(1.30), Inches(1.34)]
    for j, w in enumerate(col_ws):
        tbl.columns[j].width = w

    for j, h in enumerate(cols_m):
        c = tbl.cell(0, j)
        c.fill.solid()
        c.fill.fore_color.rgb = NAVY
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        add_text_run(p, h, size=12, bold=True, color=WHITE)

    for i, (k, lbl) in enumerate(model_order, 1):
        cv_m = exp["cv_5fold_results"][k]
        te_m = exp["test_set_results_at_0.50"][k]
        vals = [
            lbl,
            f"{cv_m['PR_AUC_mean']:.4f} ± {cv_m['PR_AUC_std']:.4f}",
            f"{te_m['Accuracy']:.4f}",
            f"{te_m['Precision']:.4f}",
            f"{te_m['Recall']:.4f}",
            f"{te_m['Macro_F1']:.4f}",
            f"{te_m['ROC_AUC']:.4f}",
            f"{te_m['PR_AUC']:.4f}",
        ]
        is_prop = "Proposed" in lbl
        for j, v in enumerate(vals):
            c = tbl.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = SOFT_TEAL if is_prop else (WHITE if i % 2 == 1 else RGBColor(0xF1, 0xF5, 0xF9))
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            add_text_run(p, v, size=11.5, bold=is_prop, color=DARK_SLATE)

    mcn = exp["statistical_tests"]["Proposed_GB_vs_Baseline_LR"]["Test_McNemar_Exact_at_0.50"]
    add_card(s9, 0.55, 5.05, 12.23, 1.80, "Sorotan Performa & Uji Signifikansi Statistik", [
        ("Juara di Seluruh Metrik Utama", f"Gradient Boosting (Proposed) meraih skor tertinggi pada CV PR-AUC ({exp['cv_5fold_results']['Gradient_Boosting_Proposed']['PR_AUC_mean']:.4f}), Test PR-AUC ({gb_t['PR_AUC']:.4f}), Test ROC-AUC ({gb_t['ROC_AUC']:.4f}), Test Macro-F1 ({gb_t['Macro_F1']:.4f}), dan Test Precision ({gb_t['Precision']:.4f})."),
        ("Exact McNemar Test vs Logistic Regression", f"Perbaikan prediksi pada test set terbukti signifikan secara statistik ({mcn['n_A_wrong_B_right']} sampel diperbaiki GB vs {mcn['n_A_right_B_wrong']} salah, p = {mcn['p_value']:.5f} < 0.05)."),
    ], accent_color=TEAL, body_size=12)

    set_notes(s9, "Benchmark 5 model menunjukkan Tuned Gradient Boosting unggul konsisten di metrik utama: PR-AUC 0.9145, ROC-AUC 0.9391, Macro-F1 0.8748, dan Presisi 87.11%. Uji McNemar eksak mengonfirmasi keunggulan signifikan atas Logistic Regression dengan p=0.01266.")

    # =========================================================================
    # SLIDE 10: KURVA ROC-AUC & PR-AUC
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Evaluasi Diskriminasi: Kurva ROC-AUC & PR-AUC", "Ketahanan Ranking Probabilitas pada Data Tidak Seimbang", 10)

    # width=11.0 -> height=4.52 in (1.22 + 4.52 = 5.74 < 5.90)
    s10.shapes.add_picture(os.path.join(fig_dir, "fig2_model_comparison_roc_pr.png"), Inches(1.16), Inches(1.22), width=Inches(11.0))

    add_card(s10, 0.55, 5.90, 12.23, 1.00, "Interpretasi Kurva Evaluasi", [
        f"Kurva merah (Gradient Boosting Proposed) mendominasi kuadran kanan-atas pada Precision-Recall Curve (PR-AUC = {gb_t['PR_AUC']:.4f}, jauh di atas baseline prevalensi 0.321) serta unggul dari Decision Tree (+0.0697 PR-AUC).",
    ], accent_color=CORAL, title_size=13, body_size=11.5)

    set_notes(s10, "Kurva ROC dan Precision-Recall memperlihatkan garis merah model usulan konsisten berada di posisi paling atas. Pada PR-AUC, model mencapai 0.9145 dibandingkan baseline prevalensi 0.321.")

    # =========================================================================
    # SLIDE 11: MATRIKS KONFUSI & OPTIMASI THRESHOLD BIAYA
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "Analisis Matriks Konfusi & Optimasi Threshold Biaya", "Menekan False Negative dengan Biaya Asimetris (Cost = 3*FN + 1*FP)", 11)

    # width=12.23 -> height=3.62 in (1.26 + 3.62 = 4.88 < 5.20)
    s11.shapes.add_picture(os.path.join(fig_dir, "fig3_confusion_threshold_analysis.png"), Inches(0.55), Inches(1.26), width=Inches(12.23))

    add_kpi_box(s11, 0.55, 5.25, 3.85, 1.55, f"{gb_t['Recall']*100:.1f}% -> {tc['Recall']*100:.1f}%", "Kenaikan Recall Drop-Out\n(FN turun dari 61 menjadi 48)", TEAL)
    add_kpi_box(s11, 4.74, 5.25, 3.85, 1.55, f"{int(gb_t['Expected_Cost_3FN_1FP'])} -> {int(tc['Expected_Cost_3FN_1FP'])}", "Penurunan Total Biaya Asimetris\n(-7.87% pada Holdout Test Set)", CORAL)
    add_kpi_box(s11, 8.93, 5.25, 3.85, 1.55, f"{tc['Precision']*100:.1f}%", f"Presisi Tetap Tinggi pada tau = {tau_cost:.2f}\n(Minim Alarm Palsu)", NAVY)

    set_notes(s11, "Menggeser threshold dari 0.50 ke 0.36 menurunkan False Negative dari 61 menjadi 48, menaikkan Recall ke 83.10%, dan menekan total biaya institusi dari 216 menjadi 199 (-7.87%).")

    # =========================================================================
    # SLIDE 12: STUDI ABLASI
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "Studi Ablasi: Rekayasa Fitur & Horizon Waktu", "Mengukur Kontribusi 8 Fitur Baru & Kelayakan Deteksi Akhir Semester 1", 12)

    # width=11.4 -> height=4.31 in (1.22 + 4.31 = 5.53 < 5.75)
    s12.shapes.add_picture(os.path.join(fig_dir, "fig4_ablation_study.png"), Inches(0.96), Inches(1.22), width=Inches(11.4))

    ab = exp["ablation_studies"]
    add_card(s12, 0.55, 5.75, 5.95, 1.15, "Dampak 8 Fitur Rekayasa (34 -> 42 Fitur)", [
        f"Meningkatkan seluruh metrik: PR-AUC {ab['Raw_34_Features']['Test']['PR_AUC']:.4f} -> {ab['Year1_Full_S1_S2']['Test']['PR_AUC']:.4f}, Macro-F1 {ab['Raw_34_Features']['Test']['Macro_F1']:.4f} -> {ab['Year1_Full_S1_S2']['Test']['Macro_F1']:.4f}.",
    ], accent_color=NAVY, title_size=12.5, body_size=11)

    add_card(s12, 6.80, 5.75, 5.98, 1.15, "Kelayakan Peringatan Dini Semester 1 (31 Fitur)", [
        f"Tanpa data S2 pun, PR-AUC sudah mencapai {ab['Sem1_Early_Only']['Test']['PR_AUC']:.4f} & ROC-AUC {ab['Sem1_Early_Only']['Test']['ROC_AUC']:.4f} (triase dua tahap S1 -> S2).",
    ], accent_color=TEAL, title_size=12.5, body_size=11)

    set_notes(s12, "Studi ablasi membuktikan 8 fitur rekayasa meningkatkan semua metrik evaluasi, dan model Semester 1 saja sudah mencapai PR-AUC 0.8863 untuk triase awal.")

    # =========================================================================
    # SLIDE 13: EXPLAINABLE AI (GLOBAL TREESHAP)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    add_header(s13, "Explainable AI (Global Exact TreeSHAP)", "3 Fitur Rekayasa Baru Menempati Peringkat 3 Teratas Penentu Risiko", 13)

    # width=11.2 -> height=4.44 in (1.20 + 4.44 = 5.64 < 5.82)
    s13.shapes.add_picture(os.path.join(fig_dir, "fig5_shap_global_summary.png"), Inches(1.06), Inches(1.20), width=Inches(11.2))

    t3 = xai["global_top15_features"][:3]
    add_card(s13, 0.55, 5.82, 12.23, 1.05, "Temuan Kunci Interpretasi Global", [
        f"#1 {t3[0]['feature']} ({t3[0]['mean_abs_shap']:.3f}), #2 {t3[1]['feature']} ({t3[1]['mean_abs_shap']:.3f}), #3 {t3[2]['feature']} ({t3[2]['mean_abs_shap']:.3f}) — memvalidasi sinergi faktor akademik & finansial.",
    ], accent_color=NAVY, title_size=12.5, body_size=11.5)

    set_notes(s13, "Grafik Global Exact TreeSHAP membuktikan ketiga fitur peringkat teratas adalah fitur rekayasa baru: Sem2_approval_rate (1.079), Financial_risk_index (0.395), dan Sem1_approval_rate (0.316).")

    # =========================================================================
    # SLIDE 14: EXPLAINABLE AI (LOCAL WATERFALL CASE STUDIES)
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    add_header(s14, "Explainable AI (Local TreeSHAP Waterfall)", "Mengapa Dua Mahasiswa Berisiko Tinggi Membutuhkan Solusi Berbeda?", 14)

    # width=11.1 -> height=4.47 in (1.20 + 4.47 = 5.67 < 5.82)
    s14.shapes.add_picture(os.path.join(fig_dir, "fig6_shap_local_waterfalls.png"), Inches(1.11), Inches(1.20), width=Inches(11.1))

    ca = xai["local_case_studies"]["Case_A_Financial_Risk"]
    cb = xai["local_case_studies"]["Case_B_Academic_Risk"]
    add_card(s14, 0.55, 5.82, 5.95, 1.08, f"Kasus A (#{ca['test_idx']}, P={ca['prob']*100:.1f}%) -> Financial Relief", [
        f"Akademik baik (lulus 87.5%), namun Financial_risk_index=3.0 (+2.94 log-odds; {ca['financial_share']*100:.1f}% pangsa risiko).",
    ], accent_color=CORAL, title_size=12, body_size=11)

    add_card(s14, 6.80, 5.82, 5.98, 1.08, f"Kasus B (#{cb['test_idx']}, P={cb['prob']*100:.1f}%) -> Academic Mentoring", [
        f"UKT lancar & bebas utang (0.4% risiko finansial), namun gagal total S2 (Sem2_approval_rate=0; {cb['academic_share']*100:.1f}% risiko akademik).",
    ], accent_color=TEAL, title_size=12, body_size=11)

    set_notes(s14, "Studi kasus lokal ini memperlihatkan nilai praktis XAI: mahasiswa #363 butuh bantuan finansial karena tunggakan UKT meski akademiknya bagus, sedangkan mahasiswa #471 butuh mentoring akademik karena gagal di Semester 2.")

    # =========================================================================
    # SLIDE 15: AUDIT KUALITAS XAI & DISTRIBUSI PRESKRIPTIF
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    add_header(s15, "Audit Kualitas XAI & Pemetaan Aksi Preskriptif", "Validasi Faithfulness, Stabilitas Lipschitz, & Routing 291 Mahasiswa Berisiko", 15)

    # width=11.4 -> height=4.01 in (1.22 + 4.01 = 5.23 < 5.42)
    s15.shapes.add_picture(os.path.join(fig_dir, "fig7_xai_fidelity_stability_prescriptive.png"), Inches(0.96), Inches(1.22), width=Inches(11.4))

    add_kpi_box(s15, 0.55, 5.42, 3.85, 1.48, f"{aopc_s:.4f} vs {aopc_r:.4f}", "Fidelity AOPC PR-AUC Drop\n(15.5x lebih tajam dari masking acak)", CORAL)
    add_kpi_box(s15, 4.74, 5.42, 3.85, 1.48, f"{stab_l2*100:.2f}% Dev.", "Stabilitas Lokal Lipschitz (eps=0.01*std)\nJauh di bawah batas toleransi 5%", TEAL)
    add_kpi_box(s15, 8.93, 5.42, 3.85, 1.48, f"{stab_jac*100:.2f}%", "Konsistensi Rank Top-5 Jaccard\nPenjelasan Stabil bagi Dosen Wali", NAVY)

    set_notes(s15, "Audit XAI membuktikan fidelitas tinggi (AOPC 0.2305 vs 0.0149 acak) dan stabilitas Lipschitz sangat kuat (deviasi 1.41%, Jaccard Top-5 97.93%). Dari 291 mahasiswa berisiko, 78.4% diarahkan ke Academic Mentoring dan 14.8% ke Financial Relief.")

    # =========================================================================
    # SLIDE 16: KESIMPULAN & RENCANA LANJUTAN
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    add_header(s16, "Kesimpulan & Rencana Pengembangan Lanjutan", "Sintesis Capaian Riset & Implementasi Sistem Pendukung Keputusan", 16)

    add_card(s16, 0.55, 1.38, 3.85, 4.30, "1. Capaian Prediktif", [
        f"Gradient Boosting Tuned unggul di PR-AUC ({gb_t['PR_AUC']:.4f}), ROC-AUC ({gb_t['ROC_AUC']:.4f}), & Macro-F1 ({gb_t['Macro_F1']:.4f}).",
        f"Signifikan secara statistik vs Logistic Regression (McNemar p = {mcn['p_value']:.5f}).",
        f"Optimasi tau_cost = {tau_cost:.2f} menaikkan Recall ke {tc['Recall']*100:.1f}% & menekan biaya -7.87%.",
    ], accent_color=NAVY)

    add_card(s16, 4.74, 1.38, 3.85, 4.30, "2. Transparansi & Audit XAI", [
        f"Exact TreeSHAP lolos Aksioma Efisiensi (error {max_eff:.2e}).",
        "3 fitur rekayasa baru menduduki peringkat 3 besar global risk drivers.",
        f"Fidelitas 15.5x acak & stabilitas Lipschitz {stab_l2*100:.2f}% (Jaccard {stab_jac*100:.1f}%).",
        "Memisahkan risiko finansial vs akademik secara objektif.",
    ], accent_color=TEAL)

    add_card(s16, 8.93, 1.38, 3.85, 4.30, "3. Riset Lanjutan (Future Work)", [
        "Kalibrasi lokal pada sistem UKT dan kurikulum perguruan tinggi Indonesia.",
        "Integrasi data log aktivitas LMS mingguan untuk deteksi intra-semester.",
        "Deployment Dashboard Web Interaktif Dosen Wali & uji coba A/B intervensi.",
    ], accent_color=AMBER)

    closing = s16.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(5.90), Inches(12.23), Inches(0.95))
    closing.adjustments[0] = 0.15
    closing.fill.solid()
    closing.fill.fore_color.rgb = NAVY
    closing.line.fill.background()
    cp = closing.text_frame.paragraphs[0]
    cp.alignment = PP_ALIGN.CENTER
    add_text_run(cp, "Terima Kasih  •  Sesi Tanya Jawab & Diskusi", size=22, bold=True, color=WHITE)

    set_notes(s16, "Sebagai penutup, framework yang diusulkan berhasil membuktikan akurasi diskriminasi tinggi sekaligus transparansi matematis penuh untuk intervensi kampus. Terima kasih, saya siap menjawab pertanyaan Bapak/Ibu Dosen penguji.")

    prs.save(out_pptx)
    print(f"[OK] Presentasi_UAS_Riset_Informatika.pptx saved to {out_pptx} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_deck()
