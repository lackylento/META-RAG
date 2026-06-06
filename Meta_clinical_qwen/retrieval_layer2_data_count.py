import xml.etree.ElementTree as ET
import json
import random
import sys

# ========== 通用辅助函数 ==========
def load_json_or_jsonl(path):
    """自动识别并加载 JSON 或 JSONL 文件"""
    with open(path, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)

        if first_char == "[":
            # JSON 数组
            return json.load(f)
        else:
            # JSONL 文件
            data = []
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"[JSONL 解析错误] {e} | 行内容: {line[:50]}...")
            return data


def extract_date(element):
    """提取年月日信息"""
    year = element.findtext('Year')
    month = element.findtext('Month')
    day = element.findtext('Day')
    return f"{year}-{month.zfill(2)}-{day.zfill(2)}" if year and month and day else None


def find_all_tags(root, tag_name):
    """全局搜索标签"""
    return root.findall(f'.//{tag_name}')


# ========== 主要信息提取函数 ==========
def extract_info(root):
    info = {
        "date_revised": None,
        "article_title": None,
        "abstract_text": None,
        "publication_type": [],
        "article_date": None,
        "citation_subset": None,
        "mesh_headings": [],
        "reference_count": 0,
        "level_score": 1
    }

    for element in root:
        if element.tag == "MedlineCitation":
            # DateRevised
            date_revised = element.find('DateRevised')
            if date_revised is not None:
                info["date_revised"] = extract_date(date_revised)

            # CitationSubset
            citation_subset = element.findtext('CitationSubset')
            if citation_subset:
                info["citation_subset"] = citation_subset

            # Mesh headings
            mesh_heading_list = element.find('MeshHeadingList')
            if mesh_heading_list is not None:
                for mesh_heading in mesh_heading_list.findall('MeshHeading'):
                    dn = mesh_heading.findtext('DescriptorName')
                    if dn:
                        info["mesh_headings"].append(dn)

            # Article
            article = element.find('Article')
            if article is not None:
                title = article.find('ArticleTitle')
                if title is not None and title.text:
                    info["article_title"] = title.text.strip()

        elif element.tag == "PubmedData":
            info["reference_count"] = len(element.findall('.//Reference'))

    # AbstractText
    abstract_list = find_all_tags(root, 'AbstractText')
    if abstract_list:
        info["abstract_text"] = " ".join(
            [ab.text.strip() for ab in abstract_list if ab.text]
        )

    # ArticleDate
    ad = root.find('.//ArticleDate')
    if ad is not None:
        info["article_date"] = extract_date(ad)

    # PublicationTypeList
    pt_list = root.find('.//PublicationTypeList')
    if pt_list is not None:
        max_score = 1
        for pt in pt_list.findall('PublicationType'):
            name = pt.text.strip() if pt.text else None
            if not name:
                continue
            info["publication_type"].append(name)

            # 证据等级评分
            if name in ["Systematic Review", "Meta-Analysis"]:
                max_score = max(max_score, 7)
            elif name in ["Randomized Controlled Trial", "Clinical Trial"]:
                max_score = max(max_score, 6)
            elif name in ["Observational Study", "Cohort Study"]:
                max_score = max(max_score, 5)
            elif name in ["Validation Study", "Evaluation Study"]:
                max_score = max(max_score, 4)
            elif name in ["Case Reports", "Comment", "Letter"]:
                max_score = max(max_score, 3)
            elif name in ["Journal Article", "Review"]:
                max_score = max(max_score, 2)

        info["level_score"] = max_score

    return info


# ========== 主处理函数 ==========
def process_file(input_path, output_path):

    global_unique_abstracts = set()

    data_list = load_json_or_jsonl(input_path)

    with open(output_path, "w", encoding="utf-8") as f_out:

        for entry in data_list:

            question = entry.get("question")
            retrieved_infos = entry.get("retrieved_info", [])

            unique_abs_this_q = set()
            new_infos = []

            for xml_data in retrieved_infos:
                if not xml_data:
                    continue

                # 修复 XML 缺失结束符
                if not xml_data.strip().endswith(">"):
                    xml_data = xml_data.strip() + ">"

                try:
                    root = ET.fromstring(xml_data)
                except ET.ParseError:
                    print(f"[XML 解析失败] question: {question}")
                    continue

                info = extract_info(root)

                abs_text = info.get("abstract_text")

                if abs_text:
                    if abs_text not in unique_abs_this_q:
                        unique_abs_this_q.add(abs_text)
                        global_unique_abstracts.add(abs_text)
                        new_infos.append(info)
                else:
                    new_infos.append(info)

            # 超过 15 条随机抽样
            if len(new_infos) > 15:
                new_infos = random.sample(new_infos, 15)

            # 输出（保持 JSONL）
            output_obj = {
                "question": entry.get("question"),
                "options": entry.get("options"),
                "answer": entry.get("answer"),
                "retrieved_info": new_infos
            }
            f_out.write(json.dumps(output_obj, ensure_ascii=False) + "\n")

            print(f"Question: {question}, 不重复 abstract_text 数量: {len(unique_abs_this_q)}")

    print(f"全局不重复 abstract_text 数量: {len(global_unique_abstracts)}")


# ========== 程序执行入口 ==========
if __name__ == "__main__":
    input_file = "llama_evidence_extracted_final3.json"
    output_file = "llama_evidence_processed_final3.jsonl"

    process_file(input_file, output_file)
