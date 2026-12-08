"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_finite_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k phải là int.")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict.")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("Ba dict phải khác rỗng và có cùng tập ID.")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters phải là int dương.")
    if type(seed) is not int:
        raise ValueError("seed phải là int.")

    by_family: dict[str, list[float]] = defaultdict(list)
    all_deltas: list[float] = []
    for task_id in sorted(a.keys()):
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("ID phải là str khác rỗng.")
        va, vb, fam = a[task_id], b[task_id], families[task_id]
        if not _is_finite_number(va) or not _is_finite_number(vb):
            raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Tên họ phải là str khác rỗng.")
        delta = float(va) - float(vb)
        by_family[fam].append(delta)
        all_deltas.append(delta)

    point = sum(all_deltas) / len(all_deltas)
    ordered_groups = [by_family[fam] for fam in sorted(by_family.keys())]
    total_n = len(all_deltas)
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for group in ordered_groups:
            m = len(group)
            for _ in range(m):
                total += group[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def _aggregate_group(group_rows: list[dict], k_values: tuple[int, ...]) -> dict:
    by_id: dict[str, list[dict]] = defaultdict(list)
    greedy_correct: list[int] = []
    formatted_sum = 0
    truncated_sum = 0
    length_sum = 0
    for row in group_rows:
        by_id[row["id"]].append(row)
        if row["greedy"]:
            greedy_correct.append(row["correct"])
        formatted_sum += int(row["formatted"])
        truncated_sum += int(row["truncated"])
        length_sum += row["length"]

    n_ids = len(by_id)
    n_rows = len(group_rows)
    out: dict = {}
    for k in k_values:
        total_pk = 0.0
        for id_rows in by_id.values():
            sampled = [r for r in id_rows if not r["greedy"]]
            c = sum(r["correct"] for r in sampled)
            total_pk += pass_at_k(len(sampled), c, k)
        out[f"pass_at_{k}"] = float(total_pk / n_ids)

    out["greedy_accuracy"] = float(sum(greedy_correct) / len(greedy_correct))
    out["format_rate"] = float(formatted_sum / n_rows)
    out["truncation_rate"] = float(truncated_sum / n_rows)
    out["mean_length"] = float(length_sum / n_rows)
    return out


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, (str, bytes)):
        raise ValueError("k_list phải là dãy int dương.")
    try:
        k_values = tuple(k_list)
    except TypeError as error:
        raise ValueError("k_list phải là dãy int dương.") from error
    if len(set(k_values)) != len(k_values) or any(type(k) is not int or k < 1 for k in k_values):
        raise ValueError("k_list phải chứa các int dương duy nhất.")

    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    pair_families: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # [sampled, greedy]

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt.strip():
            raise ValueError("checkpoint phải là str khác rỗng.")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("id phải là str khác rỗng.")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if type(length) is not int or length < 0:
            raise ValueError("length phải là int không âm.")

        pair = (ckpt, task_id)
        if pair in pair_families and pair_families[pair] != fam:
            raise ValueError("Một cặp (checkpoint, id) chỉ được thuộc một họ.")
        pair_families[pair] = fam
        if sample_idx in pair_samples[pair]:
            raise ValueError("Trùng sample_idx trong cặp (checkpoint, id).")
        pair_samples[pair].add(sample_idx)
        pair_counts[pair][1 if greedy else 0] += 1
        by_ckpt[ckpt].append(row)

    for pair, (n_sampled, n_greedy) in pair_counts.items():
        if n_greedy != 1 or n_sampled < 1:
            raise ValueError(f"Cặp {pair} phải có đúng 1 greedy và >= 1 mẫu thường.")
        if any(k > n_sampled for k in k_values):
            raise ValueError(f"k trong k_list vượt quá số mẫu thường của {pair}.")

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        summary = _aggregate_group(ckpt_rows, k_values)
        fam_rows: dict[str, list[dict]] = defaultdict(list)
        for row in ckpt_rows:
            fam_rows[row["family"]].append(row)
        summary["by_family"] = {
            fam: _aggregate_group(fam_rows[fam], k_values)
            for fam in sorted(fam_rows.keys())
        }
        result[ckpt] = summary
    return result
