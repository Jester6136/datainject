import asyncio
import json
from typing import Any, Dict
from litellm import acompletion
from json_repair import repair_json

BASE_URL = "http://localhost:5557/v1"
MODEL = "openai/cpatonn/Qwen3-4B-Instruct-2507-AWQ-4bit"

def schema() -> Dict[str, Any]:
    return {
        "Đăng ký": {
            "Giấy chứng nhận": {
                "Số phát hành giấy chứng nhận": "",
                "Mã vạch": "",
                "Số vào sổ": "",
                "Ngày cấp GCN": "",
            },
            "Chủ sử dụng": [
                {
                    "Loại đối tượng": "",
                    "Tên chủ": "",
                    "Năm sinh": "",
                    "Giới tính": "",
                    "Loại giấy tờ": "",
                    "Số giấy tờ": "",
                    "Ngày cấp định danh": "",
                    "Nơi cấp": "",
                    "Địa chỉ": "",
                }
            ],
            "Thửa đất": [
                {
                    "Số thứ tự thửa": "",
                    "Số hiệu tờ bản đồ": "",
                    "Diện tích": "",
                    "Địa chỉ": "",
                    "Mục đích sử dụng": [
                        {
                            "Loại mục đích": "",
                            "Diện tích": "",
                            "Sử dụng chung": "",
                            "Thời hạn sử dụng": "",
                            "Ngày hết hạn sử dụng": "",
                            "Nguồn gốc chi tiết": "",
                        }
                    ]
                }
            ],
            "Thông tin nhà ở": [
                {
                    "Loại tài sản gắn liền với đất": "",
                    "Khu nhà chung cư, nhà hỗn hợp": "",
                    "Nhà chung cư": "",
                    "Số căn hộ": "",
                    "Diện tích xây dựng": "",
                    "Diện tích sàn": "",
                    "Hình thức sở hữu": "",
                    "Thời hạn sở hữu": "",
                    "Cấp hạng": "",
                }
            ]
        }
    }


def prompting(text_content, schema):
    prompt = f"""
Bạn là chuyên gia trích xuất thông tin từ Giấy chứng nhận quyền sử dụng đất, quyền sở hữu nhà ở và tài sản khác gắn liền với đất (GCN) tại Việt Nam.
Hãy phân tích nội dung văn bản được cung cấp và trích xuất thông tin vào đúng các trường trong cấu trúc JSON sau.
Nhiệm vụ của bạn là điền vào file JSON dưới đây:

{schema}

Nội dung văn bản để trích xuất:
```{text_content}```

### Hướng dẫn chi tiết các trường quan trọng cần trích xuất

**1. Giấy chứng nhận**

* **Số phát hành giấy chứng nhận**: chuỗi (str), định dạng gồm 2 chữ cái in hoa + 4–6 chữ số.  
  - Ưu tiên lấy các chuỗi xuất hiện gần "<extra_1>:" hoặc dưới địa chỉ thường trú.  
  - Nếu không có nhãn rõ ràng, hãy kiểm tra các ký hiệu gần đầu văn bản, ví dụ: ĐQ 006624, CT 651578, AN 854124,…  
  - Không đoán các số không hợp lệ, để trống nếu không tìm thấy định dạng phù hợp.
**Mã vạch (nếu có)**: trích xuất chuỗi mã vạch xuất hiện gần phần xác nhận cơ quan hoặc cuối trang GCN.
* **Số vào sổ**: chuỗi (str).
* **Ngày cấp GCN**: ngày tháng năm, định dạng `dd/mm/yyyy`.

**2. Chủ sử dụng**

* **Loại đối tượng** (str), chọn một trong:
    "`Vợ chồng`: có 2 người trong Người sử dụng đất, chủ sở hữu nhà ở và tài sản khác gắn liền với đất"
    "`Hộ gia đình`: nhiều người cùng đứng tên thuộc một hộ, không phải chỉ 2 người vợ chồng."
    "`Đồng sử dụng`: nhiều người sử dụng nhưng không phải hộ gia đình, văn bản chứa 'Đồng sử dụng'."
    "`Cộng đồng`: chủ thể là cộng đồng hoặc nhóm dân cư, xuất hiện 'cộng đồng dân cư', 'xã hội', hoặc chỉ định nhóm dân cư."
    "`Cá nhân`: có 1 người trong Người sử dụng đất, chủ sở hữu nhà ở và tài sản khác gắn liền với đất"
    "`Tổ chức`: quyền sở hữu thuộc cơ quan, tổ chức, công ty, trường học, UBND, hoặc văn bản chứa tên tổ chức hoặc các từ như 'Công ty', 'UBND', 'Trường học'."
* **Tên chủ**: tên người sở hữu đất/tài sản gắn liền với đất.
* **Năm sinh**: số nguyên (int), năm sinh của chủ sử dụng.
* **Giới tính**: True nếu nam, False nếu nữ.
* **Loại giấy tờ**: str, “Chứng minh nhân dân” hoặc “Căn cước công dân”.
* **Số giấy tờ**: số CMND/CCCD (9 hoặc 12 chữ số).
* **Ngày cấp định danh**: định dạng `dd/mm/yyyy`.
* **Nơi cấp**: nơi cấp giấy tờ.
* **Địa chỉ**: địa chỉ đầy đủ.

**3. Thửa đất (1 thửa đất có nhiều mục đích sử dụng)**

* **Thửa đất**:
  * Số thứ tự thửa: int.
  * Số hiệu tờ bản đồ: int.
  * Diện tích: float.
  * Địa chỉ: địa chỉ thửa đất.
  * **Mục đích sử dụng** (có thể nhiều mục):
    * Loại mục đích: str.
    * Diện tích tương ứng: float.
    * Sử dụng chung: True nếu có, False nếu không.
    * Thời hạn sử dụng: thời hạn sử dụng thửa đất.
    * Ngày hết hạn: dd/mm/yyyy nếu có, để trống nếu không.
    * Nguồn gốc chi tiết: nguồn gốc sử dụng đất.

**4. Thông tin nhà ở**

* Loại tài sản gắn liền với đất: ví dụ Nhà ở riêng lẻ, Căn hộ chung cư…
* Khu nhà chung cư / nhà hỗn hợp: tên khu.
* Nhà chung cư: tên nhà chung cư.
* Số căn hộ: số căn hộ.
* Diện tích xây dựng: float.
* Diện tích sàn: float.
* Hình thức sở hữu: quyền sở hữu tài sản.
* Thời hạn sở hữu: thời gian sở hữu.
* Cấp hạng: cấp hạng của tài sản.

Lưu ý:
- Nếu văn bản có nhiều chủ sử dụng (ví dụ 2 người có tên khác nhau), hãy tạo nhiều phần tử trong mảng “Chủ sử dụng” tương ứng với mỗi người.
- Nếu thông tin không có trong văn bản, hãy để giá trị là chuỗi rỗng ''.
- Đảm bảo JSON hợp lệ và có đúng cấu trúc như trên.
### LƯU Ý VỀ TRÍCH XUẤT SỐ GCN (Số phát hành / Số vào sổ)
* **Số phát hành** ưu tiên CAO: nếu có chuỗi gồm 2 chữ cái in hoa (A-Z) theo sau 6 chữ số, loại bỏ khoảng trắng giữa chữ và số khi lưu (ví dụ: CS 474647 → "CS474647"). Nếu chuỗi có 2 chữ cái + 4-6 chữ số cũng chấp nhận (ví dụ AB1234 → "AB1234").
* Nếu trong văn bản có nhãn rõ ràng như "Số phát hành:" hoặc "<extra_1>:" đi kèm mã, lấy mã đó làm Số phát hành. Nếu không rõ, không đoán — để chuỗi rỗng "".
* **Số vào sổ** có thể là chuỗi số hoặc chuỗi chữ + số (ví dụ 6502327, CHCET83, CHC6289). Nếu tìm thấy nhãn "Số vào sổ" hoặc đoạn gần cuối văn bản ghi "Số vào sổ cấp GCN:", lấy chính xác nội dung sau dấu ":" (giữ nguyên dạng, không xóa ký tự).
* Nếu cùng một mã xuất hiện nhiều lần, ưu tiên mã được gắn nhãn hoặc nằm gần phần cuối nơi ghi ngày/thủ tục cấp GCN (phần xác nhận cơ quan).
* Không suy đoán hay hoán đổi hai trường này — chỉ map khi có dấu hiệu trực tiếp trong văn bản.
### QUY TẮC BẮT BUỘC:

#### 1. SỐ PHÁT HÀNH GIẤY CHỨNG NHẬN
- **Chỉ lấy chuỗi có dạng: 2 chữ cái in hoa + 4–6 số** (VD: DN097155, CS474647)
- **Ưu tiên cao nhất**: chuỗi ngay sau `<extra_1>:` → ví dụ `<extra_1>: DN 097155` → lấy `"DN097155"`
- Nếu không có `<extra_1>:`, tìm chuỗi `2 chữ + số` gần đầu trang, **trước phần "Người sử dụng đất"**
- **KHÔNG lấy số chỉ toàn chữ số** (đó là mã vạch)
- **Loại bỏ khoảng trắng**: `DN 097155` → `"DN097155"`

#### 2. MÃ VẠCH
- **Chỉ lấy chuỗi số thuần túy, dài ≥ 12 số**, **ở cuối trang**
- Thường bị OCR tách thành: `1 2 0 4 0 2 4 0 0 2 7 4 6` → bạn **phải ghép lại thành 1204024002746**
- Tìm dòng có từ `## MÃ VẠCH:` (nếu có) → lấy chính xác chuỗi sau đó
- Nếu không có, tìm chuỗi số dài nhất ở **phần dưới cùng**, gần chữ ký
- **Không nhầm với Số phát hành**

#### 3. SỐ VÀO SỔ
- Tìm cụm: `Số vào sổ cấp GCN: CN04793` → lấy `"CN04793"`
- Nếu không có, tìm gần chữ ký, dưới cùng

#### 4. NGÀY CẤP
- Tìm `ngày ... tháng ... năm` gần chữ ký → chuyển thành `dd/mm/yyyy`
- Ví dụ: `Văn Giang, ngày 15 tháng 4 năm 2024` → `15/04/2024`

---

### Ví dụ minh họa từ văn bản hiện tại:
- `<extra_1>: DN 097155` → **Số phát hành = "DN097155"**
- Cuối trang: `1 2 0 4 0 2 4 0 0 2 7 4 6` → **Mã vạch = "1204024002746"**
- `Số vào sổ cấp GCN: CN04793` → **Số vào sổ = "CN04793"**

---
"""
    return prompt

async def call_model(prompt: str):
    try:
        response = await acompletion(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2000,
            #
            temperature=0.0,
            api_base=BASE_URL,
            api_key="any_key_here",  # không quan trọng với server nội bộ
            stream=False,
        )
        content = response.choices[0].message.content.strip()
        try:
            good_json = repair_json(content, return_objects=True)
            return good_json
        except Exception:
            # nếu không phải JSON hợp lệ thì trả lại chuỗi gốc
            return content
    except Exception as e:
        print("❌ Lỗi:", e)
        return None

if __name__ == "__main__":
    ocr_pages =[
  "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM  \nĐộc lập - Tự do - Hạnh phúc  \n\nGIẤY CHỨNG NHẬN  \nQUYỀN SỬ DỤNG ĐẤT  \nQUYỀN SỞ HỮU NHÀ Ở VÀ TÀI SẢN KHÁC GẮN LIỀN VỚI ĐẤT  \n\nI. Người sử dụng đất, chủ sở hữu nhà ở và tài sản khác gắn liền với đất  \n\nBà: Nguyễn Thị Cúc  \nNăm sinh: 1957, CMND số: 150785732  \nĐịa chỉ thường trú: Thôn Đào Xá, xã An Đông, huyện Quỳnh Phụ, tỉnh Thái Bình.  \n\n\"THU HỒI GIẤY CHỨNG NHẬN\"  \nĐỘC LẬP - TỰ DO - HẠNH PHÚC  \n\nBN 900465\n## <extra_1>: BN 900465",
  "II. Thửa đất, nhà ở và tài sản khác gắn liền với đất\n\n1. Thửa đất:\n\na) Thửa đất số: 239, tờ bản đồ số: 16\n\nb) Địa chỉ: Thôn Đào Xá, xã An Đồng, huyện Quỳnh Phụ, tỉnh Thái Bình\n\nc) Điện tích: 252.4 m² (bằng chữ: Hai trăm năm mươi hai phẩy bốn mét vuông)\n\nd) Hình thức sử dụng: riêng: 252.4 m², chung: không m²\n\ne) Mục đích sử dụng: Đất ở 200.0 m²\n\nĐất trồng cây lâu năm 52,4 m²\n\nf) Thời hạn sử dụng: Đất ở: Lâu dài\n\nĐất trồng cây lâu năm: Đến 31/12/2013\n\ng) Nguồn gốc sử dụng: Đất ở: Công nhận QSDĐ như giao đất có thu tiền sử dụng đất\n\nĐất trồng cây lâu năm: Nhà nước giao đất không thu tiền sử dụng đất\n\n2. Nhà ở: -/- \n\n3. Công trình xây dựng khác: -/- \n\n4. Rừng sản xuất là rừng trồng: -/- \n\n5. Cây lâu năm: -/- \n\n6. Ghi chú: Không\n\n---\n\nNgày 26 tháng 11 năm 2015  \nTM. ỦY BAN NHÂN DÂN HUYỆN QUỲNH PHỤ  \nCHỦ TỊCH  \n\nPhạm Tiến Thao  \n\nSố vào sổ cấp GCN: CH...0011  \n\n---\n\nIV. Những thay đổi sau khi cấp giấy chứng nhận  \n\nNội dung thay đổi và cơ sở pháp lý  \n\nNhận sử dụng đất......L.N......  \nTiếp tục sử dụng đến ngày 31/12/2063  \nTheo hồ sơ số......  \n\n---\n\nXác nhận của cơ quan có thẩm quyền  \n\n---\n\nBùi Ngọc Hạnh\n## <extra_2>: Phạm Tiến Thảo  \nSố vào sổ cấp GCN: CH...0011"
]
    input_ = "\n<END PAGE>\n".join(ocr_pages)   
    prompt = prompting(input_, json.dumps(schema(), ensure_ascii=False))
    # print(prompt)
    result = asyncio.run(call_model(prompt))
    print("\n=== Kết quả ===")
    print(result)
