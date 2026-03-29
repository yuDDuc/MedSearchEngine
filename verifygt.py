import os
import json
import math
import re
from pathlib import Path
from collections import defaultdict, Counter

# --- CẤU HÌNH ĐƯỜNG DẪN ---
# Chỉnh lại đường dẫn nếu bạn chạy ở thư mục khác
base_path = Path(__file__).parent / "medsearch"
data_file = base_path / "data" / "medicines.json"
index_file = base_path / "data" / "inverted_index.json"

# --- DANH SÁCH CÂU HỎI CỦA BẠN ---
queries = [
    "Vitamin b",
    "thuốc hạ sốt",
    "paracetamol",
    "thuốc nhỏ mũi",
    "thuốc trị viêm họng",
    "omega 3",
    "thuốc giảm đau",
    "thuốc giảm nhức đầu",
    "thuốc tiêu hóa",
    "thuốc trị đau răng",
    "thuốc trị mất ngủ",
    "thuốc chống say xe",
    "thuốc hạ đường huyết",
    "thuốc bổ thận",
    "thuốc trị hôi miệng"
]

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

print("Đang tải dữ liệu và chỉ mục... (vui lòng chờ)")
idx_dict = load_json(index_file)
medicines = load_json(data_file)
doc_map = {m['doc_id']: m for m in medicines}
doc_ids = list(doc_map.keys())

# --- LOGIC TF-IDF (Phỏng theo utils.py) ---
N = len(doc_ids)
term_df = {t: len(docs) for t, docs in idx_dict.items()}
postings = {t: [(did, info['tf']) for did, info in docs.items()] for t, docs in idx_dict.items()}
idf = {t: math.log(N / (df if df > 0 else 1)) for t, df in term_df.items()}

# Tính Document Norm (chuẩn hóa độ dài tài liệu)
doc_norms = defaultdict(float)
doc_vecs = defaultdict(dict)
for term, hits in postings.items():
    cur_idf = idf[term]
    for doc_id, tf in hits:
        weight = math.log(1 + tf) * cur_idf
        doc_vecs[doc_id][term] = weight
        doc_norms[doc_id] += weight ** 2

for doc_id in doc_norms:
    doc_norms[doc_id] = math.sqrt(doc_norms[doc_id])

def search(query_str, top_k=10):
    # Tách từ đơn giản (Manual tokenize để không phụ thuộc underthesea ở ngoài)
    q_tokens = query_str.lower().split() 
    q_cnt = Counter(q_tokens)
    
    q_vec = {}
    for term, tf in q_cnt.items():
        if term in idf:
            q_vec[term] = math.log(1 + tf) * idf[term]
    
    q_norm = math.sqrt(sum(w**2 for w in q_vec.values())) or 1.0
    
    scores = defaultdict(float)
    for term, wq in q_vec.items():
        if term in postings:
            for doc_id, tf in postings[term]:
                wd = doc_vecs[doc_id].get(term, 0)
                scores[doc_id] += wq * wd
                
    results = []
    for doc_id, dot in scores.items():
        sim = dot / (q_norm * doc_norms[doc_id])
        results.append((doc_id, sim))
    
    return sorted(results, key=lambda x: x[1], reverse=True)[:top_k]

# --- THỰC THI VÀ IN KẾT QUẢ ---
print("\n" + "="*50)
print("KẾT QUẢ GỢI Ý CHO GROUND TRUTH")
print("="*50)

for q in queries:
    print(f"\n🔍 Query: '{q}'")
    ranked = search(q)
    for i, (doc_id, score) in enumerate(ranked, 1):
        name = doc_map.get(doc_id, {}).get('ten_thuoc', 'N/A')
        print(f"  {i}. [{doc_id}] (Score: {score:.4f}) - {name}")

"""
🔍 Query: 'thiếu vitamin b'
  1. [thuoc_4859] (Score: 0.4621) - Thuốc Vitamin B1 250mg Mekophar điều trị tình trạng thiếu Vitamin B (10 vỉ x 10 viên)
  2. [thuoc_377] (Score: 0.4555) - Thuốc Vitamin B1 250mg Vidipha điều trị tình trạng thiếu Vitamin B (10 vỉ x 10 viên)  
  3. [thuoc_5647] (Score: 0.4395) - Thuốc B Complex C Vidipha bổ sung các vitamin nhóm B, C (100 viên)
  4. [thuoc_2115] (Score: 0.4361) - Thuốc B Complex C Vidipha bổ sung các vitamin nhóm B, C (10 vỉ x 10 viên)
  5. [thuoc_1361] (Score: 0.3877) - Viên hỗ trợ tạo máu Vitamin B Mix DHC (60 viên)
  6. [thuoc_4685] (Score: 0.3788) - Thuốc Vitamin B1 50mg Mekophar điều trị thiếu Vitamin B (100 viên)
  7. [thuoc_2697] (Score: 0.3617) - Thuốc Auvit-B50 MEYER-BPC điều trị thiếu hụt vitamin nhóm B (3 vỉ x 10 viên)
  8. [thuoc_603] (Score: 0.3610) - Thuốc Vitamin B.Vitab B12 Danapha phòng và điều trị tình trạng thiếu Calci và Vitamin B (100 viên)
  9. [thuoc_145] (Score: 0.3548) - Thuốc Meyermin Meyer-BPC dự phòng và điều trị thiếu vitamin nhóm B (10 vỉ x 10 viên)     
  10. [thuoc_1517] (Score: 0.3445) - Siro B Complex C Vidipha bổ sung các vitamin nhóm B, C (90ml)

🔍 Query: 'thuốc hạ sốt'
  1. [thuoc_274] (Score: 0.2247) - Viên nén Paralmax Extra 500mg/65mg Boston giảm đau nhẹ đến trung bình và hạ sốt  (15 vỉ x 12 viên)
  2. [thuoc_4957] (Score: 0.2154) - Thuốc tiêm truyền Parazacol 1000 Pharbaco điều trị sốt, đau ở mức độ nhẹ và vừa (100ml) 
  3. [thuoc_5211] (Score: 0.2065) - Thuốc Lodextrin Agimexpharm điều trị các triệu chứng cảm cúm, sốt, ho, nhức đầu (10 vỉ x 10 viên)
  4. [thuoc_5860] (Score: 0.1966) - Thuốc Partamol 500 Stella điều trị các cơn đau và sốt từ nhẹ đến vừa (10 vỉ x 10 viên)  
  5. [thuoc_710] (Score: 0.1931) - Dung dịch tiêm truyền tĩnh mạch Paracetamol 10mg/ml Allomed giảm các triệu chứng đau và sốt, đau đầu
  6. [thuoc_2433] (Score: 0.1930) - Thuốc Mexcold 500mg Imexpharm điều trị các chứng đau và sốt từ nhẹ đến vừa (4 vỉ 4 viên)  7. [thuoc_5128] (Score: 0.1892) - Viên nén Paracetamol 500mg Mekophar điều trị các cơn đau nhẹ và vừa, hạ sốt (20 vỉ x 10 
viên)
  8. [thuoc_289] (Score: 0.1868) - Thuốc Tatanol giảm đau, hạ sốt (10 vỉ x 10 viên)
  9. [thuoc_1085] (Score: 0.1818) - Viên nén Mexcold 500 Imexpharm điều trị đau đầu, đau răng, đau nhức bắp thịt (10 vỉ x 10 viên)
  10. [thuoc_4168] (Score: 0.1755) - Thuốc cốm Agimol 325 Agimexpharm giảm đau, hạ sốt (30 gói x 1.6g)

🔍 Query: 'paracetamol'
  1. [thuoc_4729] (Score: 0.5615) - Thuốc Methionin 250mg Domesco điều trị quá liều paracetamol (100 viên)
  2. [thuoc_710] (Score: 0.4058) - Dung dịch tiêm truyền tĩnh mạch Paracetamol 10mg/ml Allomed giảm các triệu chứng đau và sốt, đau đầu
  3. [thuoc_2611] (Score: 0.3525) - Viên nén Mexcold 650 Imexpharm điều trị đau đầu, đau răng, đau nhức bắp thịt (200 viên)
  4. [thuoc_2904] (Score: 0.3513) - Dung dịch tiêm truyền Paracetamol 1000mg Fresenius Kabi điều trị cơn đau vừa và nhẹ, các trạng thái sốt (100ml)
  5. [thuoc_1085] (Score: 0.3378) - Viên nén Mexcold 500 Imexpharm điều trị đau đầu, đau răng, đau nhức bắp thịt (10 vỉ x 10 viên)
  6. [thuoc_5792] (Score: 0.3241) - Viên nén Mexcold 650 Imexpharm giảm đau hạ sốt (10 vỉ x 10 viên)
  7. [thuoc_6353] (Score: 0.3179) - Viên nang cứng Methionine 250mg Mekophar điều trị quá liều paracetamol (100 viên)       
  8. [thuoc_4990] (Score: 0.3173) - Thuốc Sara 500mg Nakorn giúp giảm đau hạ sốt (25 vỉ x 4 viên)
  9. [thuoc_1339] (Score: 0.3122) - Thuốc Acemol 325mg Nadyphar hạ sốt và giảm đau (40 vỉ x 10 viên)
  10. [thuoc_5128] (Score: 0.2908) - Viên nén Paracetamol 500mg Mekophar điều trị các cơn đau nhẹ và vừa, hạ sốt (20 vỉ x 10 viên)

🔍 Query: 'thuốc nhỏ mũi'
  1. [thuoc_3947] (Score: 0.3725) - Thuốc nhỏ mắt, nhỏ mũi Natri Clorid 0.9% Gia Nguyễn dùng để rửa mắt, mũi (10ml)  
  2. [thuoc_286] (Score: 0.3631) - Thuốc nhỏ mắt, mũi Natri Clorid 0,9% HDPharma điều trị triệu chứng mỏi mắt, mắt đỏ, sổ mũi, nghẹt mũi (10ml)
  3. [thuoc_742] (Score: 0.3556) - Thuốc xịt mũi Nozeytin Gia Nguyễn điều trị viêm mũi dị ứng, sổ mũi, hắt hơi, ngứa mũi (15ml)
  4. [thuoc_58] (Score: 0.3378) - Hỗn dịch xịt mũi Brusonex Bruschettini điều trị chảy mũi, hắt hơi, ngứa ngáy, khó chịu ở mũi
  5. [thuoc_4116] (Score: 0.3306) - Thuốc nhỏ mũi Jazxylo Gia Nguyễn giảm ngạt mũi, sổ mũi, sung huyết (10ml)
  6. [thuoc_4402] (Score: 0.3258) - Thuốc nhỏ mắt, mũi Natri Clorid 0,9% Traphaco giảm nghẹt mũi, chảy mũi, viêm mũi dị ứng 
(10ml)
  7. [thuoc_4981] (Score: 0.3251) - Hỗn dịch xịt mũi Wizosone DK Pharma điều trị viêm mũi dị ứng, polyp mũi (120 liều xịt)  
  8. [thuoc_3554] (Score: 0.3226) - Xịt mũi Flutibest Biodeal điều trị viêm mũi dị ứng (120 liều)
  9. [thuoc_184] (Score: 0.3142) - Dung dịch uống Eucol 1.25mg/5ml CPC1HN điều trị viêm mũi dị ứng, mày đay (20 ống)        
  10. [thuoc_6236] (Score: 0.3060) - Thuốc nhỏ mắt, nhỏ mũi Natri Clorid 0,9% Haipharco giảm khô mắt, nghẹt mũi, sổ mũi (8ml)

🔍 Query: 'thuốc trị viêm họng'
  1. [thuoc_4421] (Score: 0.2612) - Thuốc Bạch Long Bổ Phổi Trừ Ho tiêu đờm, trị các chứng ho, viêm họng hạt, viêm phế quản 
(10 gói)
  2. [thuoc_3609] (Score: 0.2294) - Viên trị ho Tussiday OPC điều trị các chứng ho, đau họng, sổ mũi (10 vỉ x 10 viên)      
  3. [thuoc_438] (Score: 0.2272) - Chai xịt họng hỗ trợ bảo vệ vùng họng, giảm ho, viêm họng, làm sạch họng Sedagol (30ml)  
  4. [thuoc_2645] (Score: 0.1973) - Thuốc trị mồ hôi trộm Đức Thịnh đặc trị ra mồ hôi trộm, kém ăn, khó ngủ (200ml)
  5. [thuoc_3612] (Score: 0.1953) - Thuốc Thập Toàn Đại Bổ OPC bồi bổ khí huyết, trị suy nhược cơ thể (240 viên)
  6. [thuoc_2580] (Score: 0.1917) - Thuốc trị mồ hôi trộm Đức Thịnh đặc trị ra mồ hôi trộm, kém ăn, khó ngủ (125ml)
  7. [thuoc_2893] (Score: 0.1911) - Kem trị mụn Acnes Medical Cream điều trị mụn sưng đỏ, đau (18g)
  8. [thuoc_1221] (Score: 0.1865) - Thuốc Vitamin C 500mg SPHARM phòng và trị thiếu vitamin C (10 vỉ x 10 viên)
  9. [thuoc_594] (Score: 0.1853) - Thuốc Bổ Huyết Ích Não Bidiphar điều trị giảm trị nhớ, kém tập trung, thiểu năng tuần hoàn não (6 vỉ x 10 viên)
  10. [thuoc_1063] (Score: 0.1750) - Thuốc trị đau răng Dentanalgi OPC điều trị đau răng, viêm nướu răng, nha chu (7ml)     

🔍 Query: 'omega 3'
  1. [thuoc_1422] (Score: 0.5882) - Viên uống bổ sung Omega 3 hỗ trợ não, thị lực và tim mạch OMEGA 3 PLUS Kenko (120 viên) 
  2. [thuoc_1264] (Score: 0.5195) - Viên uống giúp chống oxy hóa, hỗ trợ tốt cho tim mạch Omega Plus 10 Vitamins For Life (60 viên)
  3. [thuoc_4369] (Score: 0.4957) - Viên uống bổ sung Omega 3-6-9, tốt cho tim mạch, não và mắt, giảm nguy cơ xơ vữa động mạch Omega 3-6-9 NatureCare (6 vỉ x 20 viên)
  4. [thuoc_1927] (Score: 0.4956) - Siro bổ não Omega Vit Botafarma (100ml)
  5. [thuoc_1979] (Score: 0.4458) - Viên uống hỗ trợ tim mạch, giảm nguy cơ xơ vữa động mạch Omega 3-6-9 Pharmekal (100 viên)
  6. [thuoc_1993] (Score: 0.3884) - Viên hỗ trợ cho tim, mắt và da Blackmores Omega Double High Strength Fish Oil (90 viên) 
  7. [thuoc_4301] (Score: 0.3743) - Viên giúp phát triển não bộ Omega 3 Fish Oil 1000mg GoodHealth (150 viên)
  8. [thuoc_4179] (Score: 0.3557) - Viên uống hỗ trợ sức khoẻ tim mạch, giảm mỡ máu, tốt cho não và thị lực Omega 3 Power DAO Nordic Health (120 viên)
  9. [thuoc_1612] (Score: 0.3372) - Siro hỗ trợ phát triển não của trẻ Fitobimbi Omega Junior (30ml)
  10. [thuoc_4743] (Score: 0.2824) - Viên uống hỗ trợ tăng tiết dịch khớp, giảm đau khớp Omexxel Arthri (3 vỉ x 10 viên)    

🔍 Query: 'thuốc giảm đau'
  1. [thuoc_691] (Score: 0.2170) - Gel uống Gebhart Davipharm điều trị triệu chứng cơn đau dạ dày (30 gói x 10g)
  2. [thuoc_4403] (Score: 0.2020) - Viên nén Mezafen 60mg Hataphar kháng viêm, giảm đau viêm khớp, đau thắt lưng (3 vỉ x 10 
viên)
  3. [thuoc_896] (Score: 0.1858) - Thuốc Cadimelcox 15 USP điều trị các cơn đau do viêm đau xương khớp, viêm khớp dạng thấp 
(10 vỉ x 10 viên)
  4. [thuoc_450] (Score: 0.1834) - Thuốc Moxydar 1500mg Grimberg điều trị đau thực quản, dạ dày (5 vỉ x 6 viên)
  5. [thuoc_1145] (Score: 0.1808) - Viên mật nghệ Cholapan OPC điều trị các chứng gan đau, mật kém, đau dạ dày (5 vỉ x 10 viên)
  6. [thuoc_3816] (Score: 0.1794) - Thuốc Arbuntec 4 Medisun điều trị ngắn hạn từ đau nhẹ đến đau vừa (3 vỉ x 10 viên)      
  7. [thuoc_4947] (Score: 0.1741) - Thuốc Talroma Korea Prime Pharma giảm đau do co thắt tiêu hóa (3 vỉ x 10 viên)
  8. [thuoc_5938] (Score: 0.1739) - Thuốc Rotundin 60 Khapharco giúp an thần, giảm đau co thắt ở đường tiêu hóa (10 vỉ x 10 
viên)
  9. [thuoc_1355] (Score: 0.1681) - Cốm Paracetamol Stada 250mg điều trị các cơn đau do cảm cúm, nhức đầu, đau họng (30 gói 
x 1g)
  10. [thuoc_3500] (Score: 0.1669) - Thuốc Papaverin 40mg Vidipha điều trị đau bụng, cơn đau quặn mật, thận (10 vỉ x 10 viên)

🔍 Query: 'thuốc giảm nhức đầu'
  1. [thuoc_1091] (Score: 0.4495) - Thuốc Co-Padein Nadyphar giảm đau nhức xương khớp, nhức đầu, nhức răng (10 vỉ x 10 viên)  2. [thuoc_1355] (Score: 0.2941) - Cốm Paracetamol Stada 250mg điều trị các cơn đau do cảm cúm, nhức đầu, đau họng (30 gói 
x 1g)
  3. [thuoc_5211] (Score: 0.2649) - Thuốc Lodextrin Agimexpharm điều trị các triệu chứng cảm cúm, sốt, ho, nhức đầu (10 vỉ x 10 viên)
  4. [thuoc_1484] (Score: 0.2521) - Thuốc Gibiba 80mg Phil điều trị thiểu năng tuần hoàn não, nhức đầu, giảm trí nhớ (10 vỉ 
 x 10 viên)
  5. [thuoc_6121] (Score: 0.2510) - Thuốc Ibuprofen 400 Vacopharm giảm nhức đầu, đau răng, đau thần kinh (10 vỉ x 10 viên)  
  6. [thuoc_2741] (Score: 0.2392) - Thuốc Ibuparavic Thành Nam giảm nhức đầu, đau răng, đau họng, đau lưng, đau cơ (10 vỉ x 
10 viên)
  7. [thuoc_6220] (Score: 0.2347) - Cao Sao Vàng OPC điều trị cảm cúm, nhức đầu (10 gói x 4g)
  8. [thuoc_1399] (Score: 0.2308) - Cao Sao Vàng Danapha điều trị cảm cúm, nhức đầu (16g)
  9. [thuoc_4193] (Score: 0.2275) - Dầu Siang Pure Oil Formula I giảm triệu chứng cảm lạnh, nhức đầu, chóng mặt, ngạt mũi (12 chai x 3ml)
  10. [thuoc_1424] (Score: 0.2269) - Thuốc Carbotrim 200mg Pharmedic điều trị nhiễm khuẩn (10 vỉ x 8 viên)

🔍 Query: 'thuốc tiêu hóa'
  1. [thuoc_3120] (Score: 0.3040) - Siro Ginkid nhuận tràng bổ sung chất xơ giúp tiêu hóa tốt, giảm táo bón (3 vỉ x 5 ống x 
10ml)
  2. [thuoc_3104] (Score: 0.2735) - Thuốc Tiêu Độc PV điều trị dị ứng, mẩn ngứa, mày đay (60 viên)
  3. [thuoc_2617] (Score: 0.2627) - Men Tiêu Hoá Ginkid bổ sung lợi khuẩn, giảm đầy bụng, khó tiêu, chướng bụng (4 vỉ x 5 ô
́ng x 5ml)
  4. [thuoc_1060] (Score: 0.2613) - Thuốc Grazyme Gracure điều trị khó tiêu, tức bụng, đầy hơi (3 vỉ x 10 viên)
  5. [thuoc_5544] (Score: 0.2446) - Men tiêu hóa Neopeptine Raptakos hỗ trợ điều trị đầy hơi, khó tiêu, biếng ăn (10 vỉ x 10 viên)
  6. [thuoc_2957] (Score: 0.2308) - Thuốc Zysmas điều trị khó tiêu, ăn không ngon, hỗ trợ tiêu hóa (3 vỉ x 10 viên)
  7. [thuoc_3634] (Score: 0.2286) - Dung dịch uống Livernin-DH 500mg/5ml Hà Tây hỗ trợ điều trị bệnh gan, rối loạn tiêu hóa 
(20 ống x 5ml)
  8. [thuoc_4720] (Score: 0.2273) - Thuốc bột Sorbitol Domesco 5g điều trị táo bón, phụ trợ chứng khó tiêu (25 gói x 5g)    
  9. [thuoc_1402] (Score: 0.2237) - Thuốc Lubicid Suspension Medisun giảm nhẹ các triệu chứng buồn nôn, ăn không tiêu (20 gói x 30ml)
  10. [thuoc_5812] (Score: 0.2162) - Thuốc Simelox Pharmedic điều trị rối loạn tiêu hóa (10 gói x 10g)

🔍 Query: 'thuốc trị đau răng'
  1. [thuoc_3609] (Score: 0.2754) - Viên trị ho Tussiday OPC điều trị các chứng ho, đau họng, sổ mũi (10 vỉ x 10 viên)
  2. [thuoc_2893] (Score: 0.2411) - Kem trị mụn Acnes Medical Cream điều trị mụn sưng đỏ, đau (18g)
  3. [thuoc_2645] (Score: 0.2368) - Thuốc trị mồ hôi trộm Đức Thịnh đặc trị ra mồ hôi trộm, kém ăn, khó ngủ (200ml)
  4. [thuoc_1063] (Score: 0.2356) - Thuốc trị đau răng Dentanalgi OPC điều trị đau răng, viêm nướu răng, nha chu (7ml)      
  5. [thuoc_3612] (Score: 0.2344) - Thuốc Thập Toàn Đại Bổ OPC bồi bổ khí huyết, trị suy nhược cơ thể (240 viên)
  6. [thuoc_2580] (Score: 0.2301) - Thuốc trị mồ hôi trộm Đức Thịnh đặc trị ra mồ hôi trộm, kém ăn, khó ngủ (125ml)
  7. [thuoc_594] (Score: 0.2225) - Thuốc Bổ Huyết Ích Não Bidiphar điều trị giảm trị nhớ, kém tập trung, thiểu năng tuần hoàn não (6 vỉ x 10 viên)
  8. [thuoc_1221] (Score: 0.2083) - Thuốc Vitamin C 500mg SPHARM phòng và trị thiếu vitamin C (10 vỉ x 10 viên)
  9. [thuoc_2967] (Score: 0.1974) - Thuốc Irbesartan-AM 150mg Meyer-BPC điều trị tăng huyết áp, bệnh thận (2 vỉ x 10 viên)  
  10. [thuoc_6419] (Score: 0.1944) - Thuốc Tomikan Nhất Nhất bổ thận, tráng dương, sinh tinh (2 vỉ x 10 viên)

🔍 Query: 'thuốc trị mất ngủ'
  1. [thuoc_3612] (Score: 0.2862) - Thuốc Thập Toàn Đại Bổ OPC bồi bổ khí huyết, trị suy nhược cơ thể (240 viên)
  2. [thuoc_2645] (Score: 0.2632) - Thuốc trị mồ hôi trộm Đức Thịnh đặc trị ra mồ hôi trộm, kém ăn, khó ngủ (200ml)
  3. [thuoc_2580] (Score: 0.2559) - Thuốc trị mồ hôi trộm Đức Thịnh đặc trị ra mồ hôi trộm, kém ăn, khó ngủ (125ml)
  4. [thuoc_3609] (Score: 0.2547) - Viên trị ho Tussiday OPC điều trị các chứng ho, đau họng, sổ mũi (10 vỉ x 10 viên)      
  5. [thuoc_594] (Score: 0.2058) - Thuốc Bổ Huyết Ích Não Bidiphar điều trị giảm trị nhớ, kém tập trung, thiểu năng tuần hoàn não (6 vỉ x 10 viên)
  6. [thuoc_2893] (Score: 0.1974) - Kem trị mụn Acnes Medical Cream điều trị mụn sưng đỏ, đau (18g)
  7. [thuoc_1221] (Score: 0.1926) - Thuốc Vitamin C 500mg SPHARM phòng và trị thiếu vitamin C (10 vỉ x 10 viên)
  8. [thuoc_2967] (Score: 0.1825) - Thuốc Irbesartan-AM 150mg Meyer-BPC điều trị tăng huyết áp, bệnh thận (2 vỉ x 10 viên)  
  9. [thuoc_1063] (Score: 0.1808) - Thuốc trị đau răng Dentanalgi OPC điều trị đau răng, viêm nướu răng, nha chu (7ml)      
  10. [thuoc_6419] (Score: 0.1798) - Thuốc Tomikan Nhất Nhất bổ thận, tráng dương, sinh tinh (2 vỉ x 10 viên)

🔍 Query: 'thuốc chống say xe'
  1. [thuoc_135] (Score: 0.2913) - Thuốc Devomir S.P.M ohòng ngừa say sóng, say tàu xe, máy bay (3 vỉ x 10 viên)
  2. [thuoc_732] (Score: 0.2911) - Thuốc chống say tàu xe Momvina Hadiphar điều trị chứng buồn nôn, nôn, chóng mặt (25 vỉ x 
4 viên)
  3. [thuoc_3213] (Score: 0.2332) - Thuốc Cinnarizin 25mg Vidipha phòng say tàu xe, rối loạn tiền đình (100 viên)
  4. [thuoc_3683] (Score: 0.2260) - Thuốc Stugon-Pharimex TV.Pharm điều trị triệu chứng hoa mắt, chóng mặt, ù tai (10 vỉ x 25 viên)
  5. [thuoc_124] (Score: 0.2260) - Viên giải rượu ME-21 Á Châu (4 viên)
  6. [thuoc_5254] (Score: 0.2195) - Thuốc Vomina Plus 50mg Medipharco phòng và điều trị triệu chứng buồn nôn, chóng mặt khi 
say tàu xe (25 vỉ x 4 viên)
  7. [thuoc_3224] (Score: 0.2142) - Thuốc Amoxycilin 250mg Vidipha điều trị nhiễm khuẩn (10 vỉ x 10 viên)
  8. [thuoc_5796] (Score: 0.2036) - Thuốc Bestrip 50mg Pharmedic phòng và điều trị các chứng buồn nôn do say tàu xe (3 vỉ x 
10 viên)
  9. [thuoc_2936] (Score: 0.1975) - Cao Sao Vàng Golden Star TW3 dùng trong cảm cúm, nhức đầu, sổ mũi, đau bụng, buồn nôn, say tàu xe (3g)
  10. [thuoc_2441] (Score: 0.1956) - Thuốc Dimenhydrinat 50mg Traphaco chống nôn, chống say tàu xe (10 vỉ x 10 viên)        

🔍 Query: 'thuốc hạ đường huyết'
  1. [thuoc_2514] (Score: 0.2367) - Viên uống giúp hạ đường, huyết hỗ trợ chuyển hóa đường Medsulin Gold Jpanwell (60 viên) 
  2. [thuoc_4596] (Score: 0.1724) - Thuốc điều kinh bổ huyết Phụ Huyết Khang YPharco điều trị rối loạn kinh nguyệt (5 vỉ x 10 viên)
  3. [thuoc_5806] (Score: 0.1493) - Thuốc Magne - B6 Stella điều trị hạ magnesium huyết nặng (5 vỉ x 10 viên)
  4. [thuoc_5748] (Score: 0.1469) - Viên giảm táo bón An Trĩ Vương Vinh Gia (3 vỉ x 10 viên)
  5. [thuoc_678] (Score: 0.1421) - Thuốc Vitamin C 0,10g Vidipha điều trị bệnh thiếu Vitamin C (200 viên)
  6. [thuoc_2087] (Score: 0.1363) - Thuốc Agimstan Agimexpharm điều trị tăng huyết áp (4 vỉ x 7 viên)
  7. [thuoc_3021] (Score: 0.1356) - Thuốc Casoran Traphaco điều trị tăng huyết áp (5 vỉ x 20 viên)
  8. [thuoc_4946] (Score: 0.1282) - Thuốc AB ExtraBone-Care+ Aus Biopharm phòng và điều trị loãng xương, bổ sung canxi (6 vỉ x 10 viên)
  9. [thuoc_5087] (Score: 0.1213) - Viên nén Majegra-100 Synmedic điều trị tình trạng suy chức năng gây cương ở nam giới (1 
vỉ x 4 viên)
  10. [thuoc_2107] (Score: 0.1147) - Dịch truyền tĩnh mạch Natri Clorid 0,9% B. Braun làm dung môi pha tiêm truyền (100ml)  

🔍 Query: 'thuốc bổ thận'
  1. [thuoc_5608] (Score: 0.4899) - Viên uống hỗ trợ bổ thận, tăng cường sinh lực Sâm Nhung Bổ Thận NV (30 viên)
  2. [thuoc_6425] (Score: 0.3855) - Hỗ trợ giảm ho Thiên Môn Bổ Phổi Bình Đông (280ml)
  3. [thuoc_3166] (Score: 0.3614) - Viên uống hỗ trợ bổ thận, tăng cường chức năng thận Vitatree Kidney Tonic (100 viên)    
  4. [thuoc_1892] (Score: 0.3274) - Thuốc Boganic Traphaco bổ gan, hỗ trợ điều trị suy giảm chức năng gan (2 vỉ x 20 viên)  
  5. [thuoc_842] (Score: 0.3226) - Thuốc Lục Vị F Bổ thận âm Fito điều trị thận âm suy tổn, chóng mặt, ù tai (40 viên)      
  6. [thuoc_1024] (Score: 0.3169) - Siro hỗ giúp giảm ho, giảm đờm, giảm đau họng Bổ Phế Lábebé (120ml)
  7. [thuoc_1207] (Score: 0.3077) - Thuốc Flavital 500 DHT bổ gan thận, mạnh gân cốt (5 vỉ x 10 viên)
  8. [thuoc_2349] (Score: 0.2982) - Siro hỗ trợ giảm ho, bổ phế Bối Mẫu Forte Mom And Baby (125ml)
  9. [thuoc_4339] (Score: 0.2759) - Viên bổ gan Boganic Premium Traphaco (30 viên)
  10. [thuoc_2896] (Score: 0.2657) - Thuốc Hoàn Bát Vị Bổ Thận Dương OPC điều trị thận dương yếu, váng đầu, ù tai (240 viên)
🔍 Query: 'thuốc trị hôi miệng'
  1. [thuoc_2027] (Score: 0.2784) - Dung dịch vệ sinh phụ nữ Phytogyno Opodis Pharma điều trị viêm nhiễm đường sinh dục (100ml)
  2. [thuoc_1063] (Score: 0.1389) - Thuốc trị đau răng Dentanalgi OPC điều trị đau răng, viêm nướu răng, nha chu (7ml)      
  3. [thuoc_3609] (Score: 0.1266) - Viên trị ho Tussiday OPC điều trị các chứng ho, đau họng, sổ mũi (10 vỉ x 10 viên)      
  4. [thuoc_2645] (Score: 0.1088) - Thuốc trị mồ hôi trộm Đức Thịnh đặc trị ra mồ hôi trộm, kém ăn, khó ngủ (200ml)
  5. [thuoc_6045] (Score: 0.1085) - Thuốc Nhiệt Miệng PV điều trị viêm loét miệng lưỡi, miệng môi sưng đau  (100 viên)      
  6. [thuoc_3612] (Score: 0.1077) - Thuốc Thập Toàn Đại Bổ OPC bồi bổ khí huyết, trị suy nhược cơ thể (240 viên)
  7. [thuoc_2580] (Score: 0.1058) - Thuốc trị mồ hôi trộm Đức Thịnh đặc trị ra mồ hôi trộm, kém ăn, khó ngủ (125ml)
  8. [thuoc_373] (Score: 0.1039) - Thuốc Nhiệt Miệng PV điều trị viêm loét miệng, lưỡi và miệng môi sưng đau (5 vỉ x 10 viên)
  9. [thuoc_594] (Score: 0.1023) - Thuốc Bổ Huyết Ích Não Bidiphar điều trị giảm trị nhớ, kém tập trung, thiểu năng tuần hoàn não (6 vỉ x 10 viên)
  10. [thuoc_3869] (Score: 0.1007) - Nước súc miệng Natri Clorid 0.9% Dược Phẩm 3/2 vệ sinh răng, miệng, họng (500ml)     
"""