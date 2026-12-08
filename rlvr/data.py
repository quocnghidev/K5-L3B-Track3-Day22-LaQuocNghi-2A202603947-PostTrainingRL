"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from .prompting import prompt_hash


def _tokenize_expr(expr: str) -> list[tuple[str, str, int, int]]:
    tokens: list[tuple[str, str, int, int]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if "0" <= ch <= "9":
            start = i
            while i < n and "0" <= expr[i] <= "9":
                i += 1
            tokens.append(("NUM", expr[start:i], start, i))
            continue
        if ch == "+":
            tokens.append(("PLUS", "+", i, i + 1))
        elif ch == "-":
            tokens.append(("MINUS", "-", i, i + 1))
        elif ch == "*":
            tokens.append(("STAR", "*", i, i + 1))
        elif ch == "(":
            tokens.append(("LPAREN", "(", i, i + 1))
        elif ch == ")":
            tokens.append(("RPAREN", ")", i, i + 1))
        else:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
        i += 1
    return tokens


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    tokens = _tokenize_expr(expr)
    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    pos = 0

    def peek() -> tuple[str, str, int, int] | None:
        return tokens[pos] if pos < len(tokens) else None

    def consume(expected: str | None = None) -> tuple[str, str, int, int]:
        nonlocal pos
        tok = peek()
        if tok is None:
            raise ValueError("Kết thúc biểu thức đột ngột.")
        if expected is not None and tok[0] != expected:
            raise ValueError(f"Kỳ vọng {expected}, gặp {tok[0]}.")
        pos += 1
        return tok

    def parse_expr() -> str:
        left = parse_term()
        while (tok := peek()) is not None and tok[0] in ("PLUS", "MINUS"):
            op_tok = consume()
            right = parse_term()
            op = op_tok[1]
            if op == "+":
                a, b = (left, right) if left <= right else (right, left)
                left = f"({a}+{b})"
            else:
                left = f"({left}-{right})"
        return left

    def parse_term() -> str:
        left = parse_factor()
        while (tok := peek()) is not None and tok[0] == "STAR":
            consume("STAR")
            right = parse_factor()
            a, b = (left, right) if left <= right else (right, left)
            left = f"({a}*{b})"
        return left

    def parse_factor() -> str:
        tok = peek()
        if tok is None:
            raise ValueError("Thiếu toán hạng.")
        kind = tok[0]
        if kind == "LPAREN":
            consume("LPAREN")
            val = parse_expr()
            consume("RPAREN")
            return val
        if kind == "NUM":
            consume("NUM")
            return str(int(tok[1]))
        if kind == "MINUS":
            minus_tok = consume("MINUS")
            num_tok = peek()
            if num_tok is None or num_tok[0] != "NUM" or num_tok[2] != minus_tok[3]:
                raise ValueError("Dấu âm phải đứng liền trước literal số nguyên.")
            consume("NUM")
            return str(int("-" + num_tok[1]))
        raise ValueError(f"Token không hợp lệ: {tok[1]!r}")

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError("Dư token ở cuối biểu thức.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list hoặc tuple.")
    if isinstance(heldout_families, (str, bytes)) or not isinstance(heldout_families, (list, tuple, set)):
        raise ValueError("heldout_families phải là tập hợp tên họ.")
    heldout_set = set()
    for fam in heldout_families:
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Tên họ held-out không hợp lệ.")
        heldout_set.add(fam)

    split_priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        orig_split = row.get("split")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        fp = expr_fingerprint(expr)
        if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("prompt phải là danh sách message dict khác rỗng.")
        p_hash = prompt_hash(prompt)
        if orig_split not in split_priority:
            raise ValueError(f"split không hợp lệ: {orig_split!r}")
        target_split = "heldout" if family in heldout_set else orig_split
        if family not in heldout_set and target_split not in ("train_pool", "dev"):
            raise ValueError("Họ ngoài heldout_families phải có split train_pool hoặc dev.")
        canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        sort_key = (row_id, split_priority[target_split], canonical_json)
        prepared.append((sort_key, row_id, p_hash, fp, target_split, row))

    prepared.sort(key=lambda item: item[0])

    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()
    for _, row_id, p_hash, fp, target_split, row in prepared:
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        result[target_split].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int >= 1.")
    return float(p ** G + (1.0 - p) ** G)


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là list hoặc tuple.")
    seen_ids: set[str] = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("id phải là str khác rỗng.")
        if row_id in seen_ids:
            raise ValueError(f"ID bị trùng: {row_id}")
        seen_ids.add(row_id)
        if not isinstance(family, str) or not family.strip():
            raise ValueError("family phải là str khác rỗng.")
        if type(c) is not int or not 0 <= c <= 8:
            raise ValueError("c phải là int trong [0, 8].")
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError("n phải bằng 8 nếu có mặt.")
    return list(passrates)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if type(n) is not int or n < 0:
        raise ValueError("n phải là int không âm.")
    if type(lo) is not int or type(hi) is not int or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")
    rows = _validate_passrates(passrates)
    eligible = sorted(
        (r for r in rows if lo <= r["c"] <= hi),
        key=lambda r: (abs(r["c"] - 4), r["id"]),
    )
    if len(eligible) < n:
        raise ValueError("Không đủ dòng đạt điều kiện.")
    if n == 0:
        return []
    if not per_family:
        return [r["id"] for r in eligible[:n]]

    grouped: dict[str, deque[str]] = {}
    for r in eligible:
        grouped.setdefault(r["family"], deque()).append(r["id"])
    families = sorted(grouped.keys())
    selected: list[str] = []
    while len(selected) < n:
        for fam in families:
            if grouped[fam]:
                selected.append(grouped[fam].popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int >= 1.")
    rows = _validate_passrates(passrates)
    if not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là list hoặc tuple.")
    by_id = {r["id"]: r["c"] for r in rows}
    seen: set[str] = set()
    for item in ids:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("ID phải là str khác rỗng.")
        if item in seen:
            raise ValueError(f"ID bị lặp trong ids: {item}")
        if item not in by_id:
            raise ValueError(f"Thiếu ID trong passrates: {item}")
        seen.add(item)
    if not ids:
        return 0.0
    total = sum(zero_std_prob(by_id[item] / 8.0, G) for item in ids)
    return float(total / len(ids))
