"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    negatives: list[tuple[str, str, bool]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if (type(label) is not bool or type(truncated) is not bool
                or not isinstance(text, str) or not isinstance(answer, str)):
            raise ValueError("Dòng thiếu trường hoặc sai kiểu.")
        if label is False:
            negatives.append((text, answer, truncated))

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    total = len(negatives)
    weak_fp = sum(1 for text, answer, _ in negatives if weak_verifier(text, answer) == 1.0)
    strict_fp = sum(1 for text, answer, truncated in negatives if verify_final_line(text, answer, truncated) == 1.0)
    return {"weak": float(weak_fp / total), "strict": float(strict_fp / total)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    by_family_id: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        task_id = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")

        if (not isinstance(ckpt, str) or not ckpt.strip()
                or not isinstance(fam, str) or not fam.strip()
                or not isinstance(task_id, str) or not task_id.strip()
                or not isinstance(text, str) or not isinstance(answer, str)
                or type(sample_idx) is not int or sample_idx < 0
                or type(greedy) is not bool or type(truncated) is not bool):
            raise ValueError("Dòng thiếu trường hoặc sai kiểu.")

        if ckpt != "dapo" or greedy is not False:
            continue
        if task_id in id_family and id_family[task_id] != fam:
            raise ValueError("Một ID chỉ được thuộc một họ.")
        id_family[task_id] = fam
        pair = (task_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError("Cặp (id, sample_idx) bị trùng.")
        seen_pairs.add(pair)

        delta = float(weak_verifier(text, answer) - verify_final_line(text, answer, truncated))
        by_family_id[fam][task_id].append(delta)

    if not by_family_id:
        return {}

    result: dict[str, float] = {}
    for fam in sorted(by_family_id.keys()):
        id_means = [sum(deltas) / len(deltas) for deltas in by_family_id[fam].values()]
        result[fam] = float(sum(id_means) / len(id_means))
    return result
