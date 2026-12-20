"""Render the review tables using the validation audit outputs."""
from pathlib import Path
import numpy as np
import pandas as pd

r=Path("outputs/thesis_experiments/04_global_retrieval/scientific_review")
v=r.parent/"val"
def read(stem): return pd.read_csv(r/(stem+".csv"))
def md(frame):
    f=frame.reset_index(drop=True).copy()
    for c in f.select_dtypes("float"):
        f[c]=f[c].map(lambda x:f"{x:.5f}" if pd.notna(x) else "—")
    return "\n".join(["| "+" | ".join(f.columns)+" |","|"+"---|"*len(f.columns),
                     *["| "+" | ".join(map(str,row))+" |" for row in f.itertuples(index=False,name=None)]])
def write(name,parts):
    (r/(name+".md")).write_text("\n\n".join(parts)+"\n",encoding="utf8")
s=pd.read_csv(v/"summary.csv")
image=s.query("mode=='image'")
g=pd.read_csv(v/"resnet50/gallery.csv")
comp=read("classification_retrieval")
near=read("nearest_neighbors")
ci=read("paired_cluster_bootstrap")
cls=pd.concat([pd.read_csv(v/m/"image_classes.csv").assign(model=m) for m in image.model])
counts=read("ceiling_counts")
crosstab=comp.groupby(["model","is_correct"]).agg(n=("AP","size"),mean_AP=("AP","mean"),top1=("P@1","mean")).reset_index()
write("ceiling_effect_analysis",["# Hiệu ứng trần trên Validation",
"AP hoàn hảo nghĩa là toàn bộ ảnh cùng lớp đứng trước mọi ảnh khác lớp. perfect_pids đếm bệnh nhân có tất cả lát đạt AP = 1. top3_loss_fraction là tỷ trọng tổng (1 − AP) do ba PID đóng góp nhiều nhất.",
md(counts),md(cls[["model","class_label","AP","P@5","PID@5","PID@10"]]),
"ConvNeXt tập trung toàn bộ thiếu hụt AP vào ba PID. ResNet và Swin có AP trung bình gần bằng nhau nhưng phân bố khác nhau: Swin có 429 ảnh AP ≥ 0,99 và không ảnh nào đạt đúng 1. Vì vậy cần giữ cả số đếm ở ngưỡng tuyệt đối và gần trần.",
"### Hình học của không gian embedding",md(read("cosine_distribution")),
"Margin là cosine positive gần nhất trừ cosine negative gần nhất, dương khi Top-1 đúng (trừ trường hợp hòa).",md(near.groupby("model").margin.agg(["min","median","mean","max"]).reset_index()),
"### Đối chiếu phân loại trên cùng image_id và PID",md(crosstab),
"Relevance nhị phân trùng với mục tiêu huấn luyện phân lớp. Embedding pre-logit giữ được ranh giới lớp và mọi hoán vị trong khối ảnh đúng lớp cho cùng AP. Không thể suy ra thứ tự trong lớp phản ánh hình thái từ các số liệu này. Hai encoder frozen vẫn còn nhiều dư địa trên tác vụ truy xuất theo lớp. Checkpoint supervised được chọn trên Validation nên đây là kết quả phát triển.",
"Biểu đồ: ap_distribution.png, patients.png, cosine.png, classification_retrieval.png."])
cases=read("case_masks")
sub=comp[comp.image_id.isin(cases.image_id)]
write("retrieval_error_analysis",["# Hai truy vấn pituitary bị ConvNeXt ghép sai Top-1",
md(cases),"Tọa độ centroid là (x/W, y/H) tính tại tâm pixel từ góc trên trái ảnh hiển thị. Cả hai vùng u chiếm khoảng 1% hoặc ít hơn khung ảnh; vị trí này không xác định bên giải phẫu. Diện tích nhỏ là giả thuyết về tác động của nền ảnh.",
md(sub[["image_id","model","ground_truth","predicted_label","p_glioma","p_meningioma","p_pituitary","P@1","AP"]]),
md(near[near.id.isin(cases.image_id)]),
"Cosine so sánh hai vector L2. Các cột p là xác suất softmax của đầu phân loại, chưa có kiểm chứng hiệu chuẩn ở đây. Hai encoder frozen chỉ có vector ảnh. Cột P@1 cho biết lỗi retrieval có đồng thời với dự đoán sai của từng classifier hay không.",
md(read("case_top10")[["model","query_id","rank","gallery_id","gallery_class","similarity"]]),
"Ảnh nguồn, đường bao mask query và ảnh ghép nhầm: error_cases.png."])
classes=g.groupby("class_label").agg(images=("image_id","size"),pids=("patient_or_cluster_id","nunique")).reset_index()
classes["images_per_pid"]=classes.images/classes.pids
classes["image_share"]=classes.images/len(g)
classes["pid_share"]=classes.pids/classes.pids.sum()
slices=g.groupby("patient_or_cluster_id").size()
write("patient_diverse_analysis",["# Đổi đơn vị ứng viên từ lát cắt sang bệnh nhân",md(classes),
f"Gallery có {len(slices)} PID, mỗi PID có {slices.min()}–{slices.max()} lát, trung vị {slices.median():g}. Với mỗi lớp, images và pids ở bảng trên lần lượt là hai mẫu số recall/AP. Số query và trọng số query vẫn giữ nguyên.",
md(s[s.model.isin(["dinov2_vits14","biomedclip_vitb16","random"])][["model","mode","mAP","P@10","PID@5","PID@10","R@10"]]),
"Ví dụ BiomedCLIP có trung bình 7,05 PID/10 ảnh, tức 2,95 vị trí lặp PID. DINOv2 có 7,70 PID, tức 2,30 vị trí lặp. Khi duyệt danh sách và giữ ảnh đầu tiên mỗi PID, các lát đúng lặp ở đầu bị thay bằng PID mới, làm P@10 giảm khoảng 0,042 ở cả hai encoder. AP toàn danh sách cho mỗi PID đúng một lần ghi điểm tại lát tốt nhất. Các lát đúng khó còn lại của PID đó không kéo AP xuống. Đồng thời thay đổi tỷ trọng lớp và trọng số bệnh nhân nhiều lát. Hai tác động cùng hiện diện, các bảng chưa tách được đóng góp nhân quả riêng.",
"Ngay cả random trên ảnh rồi giữ hạng tốt nhất cũng ưu tiên PID có nhiều cơ hội xuất hiện sớm. Baseline này dùng đúng quy tắc của từng chế độ."])
pairs=ci.query("mode=='image' and metric=='mAP' and reference in ['resnet50','swin_tiny']")
write("model_selection_validation",["# Lựa chọn tạm thời trên Validation",md(image[["model","mAP","macro_mAP","patient_mAP","P@1","P@5","P@10","PID@10","total_median_ms","peak_vram_MiB"]]),
md(pairs[["model","reference","estimate","low","high"]]),
"ConvNeXt-Tiny là ứng viên chính theo tiêu chí mAP đặt trước; đồng thời đứng đầu macro-mAP, patient-mAP và có latency trung vị thấp nhất trong 5 encoder. ResNet-50 là đối chứng có nhiều PID trong Top-10 hơn và dùng ít VRAM hơn. Swin có P@1 cao nhất; giữ Swin, BiomedCLIP và DINOv2 làm tham chiếu. Chưa khóa encoder cho Test.",
"Bootstrap percentile ghép cặp lấy 34 PID có hoàn lại 10.000 lần, seed 20261220; giữ nguyên gallery và mọi lát của PID, dùng chung lượt rút cho mọi model và mode. Patient-mAP cho mỗi PID một trọng số mỗi lần được rút. Macro-mAP bỏ lượt thiếu lớp và ghi valid. paired_cluster_bootstrap.csv chứa CI cho từng ước lượng và chênh lệch của mọi cặp encoder. Chỉ 34 cụm, ít PID lỗi, có nhiều giá trị trần và không định lượng bất định do chọn gallery hoặc checkpoint. Ba CI mAP supervised chứa 0. Các CI mang tính mô tả, không hiệu chỉnh đa so sánh."])
