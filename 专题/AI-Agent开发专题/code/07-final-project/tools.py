# 专题/AI-Agent开发专题/code/07-final-project/tools.py
"""企业知识助手 · 知识库与检索工具。

复用：
- 第 02 章 tools.py 的装饰器式工具注册机制（@tool / registry，
  自动生成 OpenAI Function Calling Schema），把"知识库检索"注册为
  标准工具，Agent 工具循环可直接调用；
- 第 04 章 long_term_memory.NGramVectorizer（内置字符 n-gram +
  余弦相似度，无需外部 embeddings API，DeepSeek 无 embeddings 接口）。

注意：第 02 章模块名与本文件同名（tools.py），为避免 sys.path
模块名冲突，这里用 importlib 以别名 tools_ch02 加载第 02 章模块；
registry 是第 02 章的全局注册表对象（含 get_weather / calculate /
get_current_time 示例工具 + 本文件注册的 search_knowledge）。

用法：
    python tools.py        # 打印已注册工具与一次检索演示
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_SRC = _DIR.parent

# ---- 以别名加载第 02 章 tools.py（同名模块冲突规避）----
_spec = importlib.util.spec_from_file_location(
    "tools_ch02", _SRC / "02-tools-mcp" / "tools.py")
_tools_ch02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tools_ch02)
registry = _tools_ch02.registry      # 第 02 章全局注册表（含 3 个示例工具）
tool = _tools_ch02.tool              # 装饰器，注册入口

# ---- 第 04 章内置轻量向量（无需 embeddings API）----
if str(_SRC / "04-context-memory") not in sys.path:
    sys.path.insert(0, str(_SRC / "04-context-memory"))
from long_term_memory import NGramVectorizer  # noqa: E402


# ==================== 内置企业知识库（演示数据）====================
BUILTIN_DOCS = [
    {"source": "员工手册", "title": "年假政策",
     "content": "入职满 1 年可享受每年 5 天年假，满 3 年 10 天，满 10 年 15 天。"
                "年假需提前 3 个工作日通过 OA 系统申请，经直属上级审批后方可休假。"
                "未休完的年假可顺延至次年 3 月底。"},
    {"source": "员工手册", "title": "考勤与弹性工作",
     "content": "公司实行弹性工作制，核心工作时间为上午 10 点到下午 4 点。"
                "每日工作满 8 小时即可，上下班时间可自由安排。"
                "迟到或早退超过 30 分钟需在 OA 系统提交补卡申请。"},
    {"source": "IT 政策", "title": "远程办公网络要求",
     "content": "远程办公必须通过公司 VPN（WireGuard 或 OpenVPN）接入内网。"
                "网络要求：下行带宽不低于 20Mbps，上行不低于 10Mbps。"
                "禁止在公共 WiFi 上传输未加密的敏感数据。"},
    {"source": "IT 政策", "title": "密码与账号安全",
     "content": "所有系统账号必须启用双因素认证（2FA）。密码长度至少 12 位，"
                "包含大小写字母、数字与特殊字符，每 90 天更换一次。"
                "禁止跨系统复用同一密码，禁止把密码写入代码或提交到代码仓库。"},
    {"source": "财务制度", "title": "报销流程",
     "content": "报销需在消费发生后 30 天内提交，通过 OA 系统上传发票与消费明细。"
                "金额 5000 元以内由部门经理审批，超过 5000 元需再经财务总监审批。"
                "发票抬头必须为公司全称。"},
    {"source": "产品 FAQ", "title": "企业知识助手产品能力",
     "content": "公司主产品为「企业知识助手」，支持内部知识库问答、多轮会话记忆、"
                "基于权限的知识检索，并可在私有化环境部署。"
                "企业版提供评估报告与灰度发布能力。"},
    {"source": "员工手册", "title": "培训与晋升",
     "content": "员工每年享有 40 小时带薪学习时间，可用于技术课程、行业会议。"
                "晋升评估每年两次（6 月与 12 月），依据绩效、技能栈与跨团队影响力综合评定。"},
    {"source": "IT 政策", "title": "数据分级",
     "content": "公司数据分为公开、内部、机密三级。机密数据（客户合同、薪资、"
                "未发布产品方案）禁止通过个人网盘、微信等渠道传输，"
                "必须走公司网盘或加密邮件。"},
]


class KnowledgeBase:
    """企业内部知识库：文档集合 + 轻量向量索引 + 相似度检索。"""

    def __init__(self, docs=None):
        self.docs = docs or BUILTIN_DOCS
        self.vectorizer = NGramVectorizer(n=3)
        self._built = False

    def build(self) -> None:
        """在全量文档上训练 IDF（写入/更新文档后需重建索引）。"""
        if not self._built:
            self.vectorizer.fit([d["content"] + d["title"] for d in self.docs])
            self._built = True

    def search(self, query: str, top_k: int = 3) -> list:
        """双通道召回：0.7 向量相似度 + 0.3 关键词重叠。"""
        self.build()
        qv = self.vectorizer.transform(query)
        q_terms = set(re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z_][A-Za-z0-9_]{2,}", query))
        scored = []
        for d in self.docs:
            text = d["content"] + d["title"]
            vec = self.vectorizer.cosine(qv, self.vectorizer.transform(text))
            kw = set(re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z_][A-Za-z0-9_]{2,}", text))
            overlap = len(kw & q_terms) / max(len(q_terms), 1)
            scored.append((0.7 * vec + 0.3 * overlap, d))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {"source": d["source"], "title": d["title"],
             "content": d["content"], "score": round(s, 4)}
            for s, d in scored[:top_k]
        ]

    def add_doc(self, source: str, title: str, content: str) -> None:
        """新增文档后重建索引（真实场景可替换为文档库/数据库）。"""
        self.docs.append({"source": source, "title": title, "content": content})
        self._built = False


# 全局知识库单例：Agent 编排与检索工具共用
KB = KnowledgeBase()


# ==================== 注册为 Agent 工具 ====================
@tool(description="在企业内部知识库中检索信息（员工手册、IT 政策、财务制度、产品 FAQ 等）。"
                  "query 为检索关键词或问题，top_k 为返回条数（默认 3）。返回 JSON 列表。")
def search_knowledge(query: str, top_k: int = 3) -> str:
    """知识库检索工具：供 Agent 工具循环按需调用。"""
    if not query or not query.strip():
        return json.dumps({"error": "query 不能为空"}, ensure_ascii=False)
    results = KB.search(query, top_k=top_k)
    return json.dumps(results, ensure_ascii=False)


if __name__ == "__main__":
    print("已注册工具:", registry.names())
    print("\n== 检索演示 ==")
    for r in KB.search("远程办公的网络要求", top_k=2):
        print(f"  [{r['score']}] {r['source']}《{r['title']}》 {r['content'][:40]}...")
