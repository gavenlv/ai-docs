// Mermaid 图表验证脚本：提取所有 md 文件中的 mermaid 代码块并用 mermaid.parse 校验
// 运行：node scripts/check_mermaid.mjs
import fs from "node:fs";
import path from "node:path";
import { JSDOM } from "jsdom";

// 为 mermaid 在 Node 中运行提供 DOM 环境（必须先于 mermaid import）
const dom = new JSDOM("<!DOCTYPE html><html><body></body></html>");
global.window = dom.window;
global.document = dom.window.document;
Object.defineProperty(global, "navigator", { value: { userAgent: "node.js" }, configurable: true });

const { default: mermaid } = await import("mermaid");
mermaid.initialize({ startOnLoad: false, securityLevel: "loose" });

const root = process.cwd();
const mdFiles = [];
const ignored = ["node_modules"];

function walk(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (ignored.includes(entry.name)) continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walk(full);
    else if (entry.name.endsWith(".md")) mdFiles.push(full);
  }
}
walk(root);

let total = 0, failed = 0;
const failures = [];

for (const file of mdFiles) {
  const content = fs.readFileSync(file, "utf8");
  const blocks = [...content.matchAll(/```mermaid\r?\n([\s\S]*?)```/g)];
  for (let i = 0; i < blocks.length; i++) {
    total++;
    const code = blocks[i][1];
    try {
      await mermaid.parse(code);
    } catch (e) {
      failed++;
      const rel = path.relative(root, file);
      const line = content.slice(0, blocks[i].index).split("\n").length;
      failures.push({ rel, line, block: i + 1, error: String(e).slice(0, 300) });
    }
  }
}

console.log(`共 ${total} 个 mermaid 图，失败 ${failed} 个`);
if (failed > 0) {
  for (const f of failures) {
    console.log(`\n[失败] ${f.rel} (第${f.line}行, 第${f.block}个图)`);
    console.log(f.error);
  }
  process.exit(1);
} else {
  console.log("全部 Mermaid 图解析通过 ✓");
}
