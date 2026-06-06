
import os
import glob
import json
import gzip
from lxml import etree as LET  # 使用 lxml 加快 XML 解析
import pickle
import random
from tqdm import tqdm
import numpy as np

# 依赖 sentence-transformers 和 faiss
from sentence_transformers import SentenceTransformer
import faiss

# ----------------------------
# 配置部分
# ----------------------------
cache_dir = "/home/mzsun/META/cache"
os.makedirs(cache_dir, exist_ok=True)

# 加载句子嵌入模型（注意确保模型名称正确，这里示例使用 "scibert_model"）
embedder = SentenceTransformer("/home/mzsun/META/scibert_model")

# 检索相关参数
final_top_k = 10       # 最终返回的文档数量（建议至少10个）
max_queries = 2000     # 最大处理的查询数量
sample_fraction = 1/4  # 文献源缩减比例（1/8）

# 文件路径设置
pubmed_gz_dir = "/home/mzsun/META/Pubmed"          # 存放 .xml.gz 文件的目录
input_file = "/home/mzsun/META/asclepius.jsonl"   # 输入文件路径
evidence_output_file = "llama_evidence_extracted_final3.json"  # 输出文件路径

# 缓存文件路径
parsed_documents_cache = os.path.join(cache_dir, "parsed_documents.pkl")
embeddings_cache = os.path.join(cache_dir, "doc_embeddings.npy")
faiss_index_cache = os.path.join(cache_dir, "faiss.index")  # 可选

# ----------------------------
# XML 解析相关函数
# ----------------------------
def get_text(element, tag):
    found = element.find(tag)
    if found is not None and found.text:
        return found.text.strip()
    return ""

def get_abstract_text(article):
    abstract = article.find(".//AbstractText")
    if abstract is not None and abstract.text:
        return abstract.text.strip()
    return ""

def get_mesh_headings(medline_citation):
    mesh_elems = medline_citation.findall(".//MeshHeading/DescriptorName")
    return [mesh.text.strip() for mesh in mesh_elems if mesh.text]

def load_documents_from_gz(xml_gz_dir, sample_fraction=1/8, max_total_documents=None):
    """
    解析指定目录下的 .xml.gz 文件，随机选取部分文件进行解析，
    并提取文献信息（包括完整的 XML 字符串）。
    """
    documents = []
    gz_files = glob.glob(os.path.join(xml_gz_dir, "*.xml.gz"))
    total_files = len(gz_files)
    sample_size = max(1, int(total_files * sample_fraction))
    print(f"总共有 {total_files} 个 .xml.gz 文件，将随机选择 {sample_size} 个文件进行解析。")
    sampled_gz_files = random.sample(gz_files, sample_size)
    print(f"开始解析 {len(sampled_gz_files)} 个随机选择的 .xml.gz 文件...")
    for gz_file in tqdm(sampled_gz_files, desc="解析 XML", unit="file"):
        try:
            with gzip.open(gz_file, 'rb') as f_in:
                # 使用 lxml 的 iterparse 分段解析
                context = LET.iterparse(f_in, events=("end",), tag="PubmedArticle")
                for event, elem in context:
                    doc = {}
                    medline_citation = elem.find(".//MedlineCitation")
                    if medline_citation is None:
                        elem.clear()
                        continue
                    article = medline_citation.find(".//Article")
                    if article is None:
                        elem.clear()
                        continue
                    doc['article_title'] = get_text(article, ".//ArticleTitle")
                    doc['abstract_text'] = get_abstract_text(article)
                    doc['mesh_headings'] = get_mesh_headings(medline_citation)
                    # 保存完整 XML 字符串
                    doc['xml_str'] = LET.tostring(elem, encoding='unicode')
                    documents.append(doc)
                    if max_total_documents and len(documents) >= max_total_documents:
                        return documents
                    elem.clear()
        except Exception as e:
            print(f"解析 {gz_file} 时出错: {e}")
    print(f"共加载了 {len(documents)} 篇文献。")
    return documents

# ----------------------------
# FAISS 向量索引相关函数
# ----------------------------
def build_document_embeddings(documents):
    """
    为每篇文档生成向量表示，使用标题、摘要、MeSH 拼接后的文本作为检索内容，
    返回向量组成的 numpy 数组，同时在文档中保存拼接后的文本用于调试。
    """
    texts = []
    for doc in documents:
        content = " ".join([
            doc.get('article_title', ''),
            doc.get('abstract_text', ''),
            " ".join(doc.get('mesh_headings', []))
        ])
        texts.append(content)
        doc['search_text'] = content  # 保存拼接后的检索文本
    print("调试：文档总数：", len(texts))
    print("调试：部分生成的检索文本样例：", texts[:3])
    print("生成文档向量中...")
    embeddings = embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    print("调试：嵌入矩阵形状：", embeddings.shape)
    return embeddings

def build_faiss_index(embeddings):
    """
    使用 FAISS 构建向量索引，采用 IndexFlatL2 模型（L2距离）。
    """
    dim = embeddings.shape[1]
    print(f"调试：构建 FAISS 索引，向量维度：{dim}")
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    print("调试：FAISS 索引中向量数量：", index.ntotal)
    return index

def search_faiss(query, index, documents, top_k):
    """
    对查询文本生成向量，然后使用 FAISS 进行相似度搜索，返回前 top_k 个文档的完整 XML 字符串列表。
    """
    query_embedding = embedder.encode([query], convert_to_numpy=True)
    print("调试：查询文本：", query)
    print("调试：查询向量形状：", query_embedding.shape)
    
    distances, indices = index.search(query_embedding, top_k)
    print("调试：返回的距离：", distances)
    print("调试：返回的索引：", indices)
    
    retrieved_xml = []
    for idx in indices[0]:
        if 0 <= idx < len(documents):
            retrieved_xml.append(documents[idx]['xml_str'])
        else:
            print(f"调试：无效的索引 {idx}（有效范围应在 0 到 {len(documents)-1}）")
    return retrieved_xml

# ----------------------------
# 主程序部分
# ----------------------------
if __name__ == "__main__":
    random.seed(42)
    
    # 1. 加载或解析文献
    if os.path.exists(parsed_documents_cache):
        print("从缓存加载解析后的文献...")
        with open(parsed_documents_cache, 'rb') as f:
            documents = pickle.load(f)
        print(f"调试：加载文献数量：{len(documents)}")
    else:
        documents = load_documents_from_gz(pubmed_gz_dir, sample_fraction=sample_fraction)
        with open(parsed_documents_cache, 'wb') as f:
            pickle.dump(documents, f)
        print(f"已缓存解析后的文献到 {parsed_documents_cache}")
    
    if not documents:
        print("错误：未加载到任何文献，请检查 XML 文件是否正确。")
        exit(1)
    
    # 2. 构建或加载文档向量
    if os.path.exists(embeddings_cache):
        print("从缓存加载文档向量...")
        embeddings = np.load(embeddings_cache)
        print("调试：加载的嵌入矩阵形状：", embeddings.shape)
    else:
        embeddings = build_document_embeddings(documents)
        np.save(embeddings_cache, embeddings)
    
    # 3. 构建 FAISS 索引
    print("构建 FAISS 索引...")
    faiss_index = build_faiss_index(embeddings)
    
    # 4. 读取输入查询文件
    print("读取输入文件...")
    try:
        with open(input_file, 'r', encoding='utf-8') as f_in:
            queries = [json.loads(line) for line in f_in]
        print(f"共读取了 {len(queries)} 个查询。")
    except Exception as e:
        print(f"读取输入文件时出错: {e}")
        exit(1)
    
    queries_to_process = queries[:max_queries]
    print(f"本次将只处理前 {len(queries_to_process)} 个查询。")
    
    # 5. 处理查询并检索文献
    print("开始处理查询并检索文献...")
    with open(evidence_output_file, 'w', encoding='utf-8') as f_out:
        for query_data in tqdm(queries_to_process, desc="处理查询"):
            question = query_data['question']
            options = []
            random.shuffle(options)
            query_text = question
            print("调试：处理查询文本：", query_text)
            
            retrieved_info = search_faiss(query_text, faiss_index, documents, top_k=final_top_k)
            print("调试：检索到的文献数量：", len(retrieved_info))
            
            evidence = {
                "question": query_text,
                "options": options,
                "answer": query_data["answer"],
                "retrieved_info": retrieved_info  # 返回完整 XML 字符串列表
            }
            f_out.write(json.dumps(evidence, ensure_ascii=False) + "\n")
            f_out.flush()
    print("检索完成，结果已保存到", evidence_output_file)
