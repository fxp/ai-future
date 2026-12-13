#!/usr/bin/env node
/**
 * 每日抓取：AI 预测领域最新研究 / 博客 / 评测
 * 纯 Node 标准库 + 全局 fetch，零依赖。
 *
 * 输出：docs/journal/YYYY-MM-DD.md（结构化新条目 + 框架挂钩标注）
 * 状态：docs/journal/state.json（已见条目，跨次去重）
 *
 * 用法：
 *   node scripts/fetch_news.mjs            # 抓自上次运行以来的新条目（首次=近 7 天）
 *   node scripts/fetch_news.mjs --days 3   # 覆盖回看窗口
 */
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const JDIR = path.join(ROOT, "docs", "journal");
const STATE = path.join(JDIR, "state.json");

/* 源清单：type=rss 解析条目；type=html-list 按 slug 集合去重（新 slug 才算新） */
const SOURCES = [
  { id:"metr",      name:"METR Blog",                    type:"rss", url:"https://metr.org/blog/rss.xml",                        hooks:["A1 时程","E1 RSI","AI R&D 评测","F1 验证"] },
  { id:"aifp",      name:"AI Futures Project",           type:"rss", url:"https://blog.aifutures.org/feed",                      hooks:["SAR 时间线","AIFM","政策/pacing","F3/F4"] },
  { id:"fri",       name:"Forecasting Research Institute", type:"rss", url:"https://forecastingresearch.substack.com/feed",      hooks:["预测聚合","RSI 综述"] },
  { id:"epoch",     name:"Epoch AI · Gradient Updates",  type:"html-list", url:"https://epoch.ai/gradient-updates", listPattern:/href="(\/gradient-updates\/[^"#?]+)"/g, hooks:["A2 算力","A5 ECI","GATE","趋势"] },
  { id:"lesswrong", name:"LessWrong · Frontpage",        type:"rss", url:"https://www.lesswrong.com/feed.xml", max:10,          hooks:["RSI 模型讨论","预测评论"] },
  { id:"importai",  name:"Import AI (Jack Clark)",       type:"rss", url:"https://importai.substack.com/feed", max:6,           hooks:["实验室动态","F2/F3"] },
  { id:"act",       name:"Astral Codex Ten",             type:"rss", url:"https://astralcodexten.substack.com/feed", max:6,     hooks:["社会反应","预测评论"] },
];

/* ---------------- 小工具 ---------------- */
const stripTags = s => String(s||"").replace(/<[^>]+>/g," ").replace(/&nbsp;/g," ")
  .replace(/&amp;/g,"&").replace(/&lt;/g,"<").replace(/&gt;/g,">").replace(/&quot;/g,'"').replace(/&#39;/g,"'")
  .replace(/\s+/g," ").trim();
const cdata = s => stripTags(String(s||"").replace(/<!\[CDATA\[|\]\]>/g,""));
const fmtDate = d => d.toISOString().slice(0,10);

function loadState(){
  try { return JSON.parse(readFileSync(STATE,"utf8")); } catch { return null; }
}
function saveState(st){
  mkdirSync(JDIR,{recursive:true});
  writeFileSync(STATE, JSON.stringify(st,null,2));
}

async function getText(url){
  const r = await fetch(url, { headers:{ "User-Agent":"ai-future-dashboard/2.2 (+local research tracker)" }, signal: AbortSignal.timeout(20000) });
  if(!r.ok) throw new Error("HTTP "+r.status);
  return await r.text();
}

/* ---------------- RSS/Atom ---------------- */
function parseFeed(xml){
  const items=[];
  const blocks = xml.match(/<(item|entry)[\s\S]*?<\/\1>/g) || [];
  for(const b of blocks){
    const pick=(tag)=>{
      const m=b.match(new RegExp(`<${tag}[^>]*>([\\s\\S]*?)</${tag}>`,"i"));
      return m? m[1] : "";
    };
    let title = cdata(pick("title"));
    let link = stripTags(pick("link")) || (b.match(/<link[^>]*href="([^"]+)"/i)?.[1] ?? "");
    if(!link){ const m=b.match(/<guid[^>]*>([\s\S]*?)<\/guid>/i); link = stripTags(m?m[1]:""); }
    const dateRaw = pick("pubDate") || pick("published") || pick("updated");
    const dt = dateRaw? new Date(dateRaw) : null;
    const desc = cdata(pick("description") || pick("summary") || pick("content:encoded")).slice(0,320);
    if(title && link) items.push({ title, link: link.trim(), date: dt&&!isNaN(dt)?dt:null, desc });
  }
  return items;
}

/* ---------------- 主流程 ---------------- */
async function main(){
  const argv = process.argv.slice(2);
  let days = null;
  const di = argv.indexOf("--days"); if(di>=0) days = parseInt(argv[di+1],10)||7;
  const state = loadState() || { firstRun:true, lastRun:null, seen:{} };
  const cutoff = days? new Date(Date.now()-days*86400000)
    : (state.lastRun? new Date(new Date(state.lastRun).getTime()-36*3600*1000)  // 回看窗口多给 12h 余量
                    : new Date(Date.now()-7*86400000));

  const today = fmtDate(new Date());
  const sections = [];
  let total = 0;
  const errors = [];

  state.seen = state.seen || {};

  for(const src of SOURCES){
    let items=[], note="";
    try{
      if(src.type==="rss"){
        items = parseFeed(await getText(src.url))
          .filter(it => !it.date || it.date>=cutoff)
          .slice(0, src.max||12);
      }else if(src.type==="html-list"){
        const html = await getText(src.url);
        const seenSet = new Set(state.seen[src.id]||[]);
        const slugs=[...new Set([...html.matchAll(src.listPattern)].map(m=>m[1]))];
        const fresh = slugs.filter(s=>!seenSet.has(s)).slice(0,5);
        items=[];
        for(const s of fresh){
          const link="https://epoch.ai"+s;
          let title="", date=null;
          try{ // 取详情页标题与日期（每天最多 5 个新条目）
            const page=await getText(link);
            title = stripTags(page.match(/<meta property="og:title" content="([^"]+)"/)?.[1] || page.match(/<title>([^<]+)<\/title>/i)?.[1]);
            const dm = page.match(/<meta property="article:published_time" content="([^"]+)"/) || page.match(/(\w{3}, \d{1,2} \w{3} 202\d)/);
            if(dm){ const d2=new Date(dm[1]); if(!isNaN(d2)) date=d2; }
          }catch{ title=""; }
          items.push({ title: title||"(详见链接)", link, date, desc:"" });
        }
        state.seen[src.id]=slugs;
      }
    }catch(e){
      errors.push(`${src.name}: ${e.message}`);
      sections.push(`### ${src.name}\n> ⚠️ 抓取失败：${e.message}\n`);
      continue;
    }
    // 去重（按 link）
    const seenKeys = new Set(state.seen[src.id+"_links"]||[]);
    const fresh = items.filter(it=>!seenKeys.has(it.link));
    if(src.type!=="html-list"){
      state.seen[src.id+"_links"]=[...fresh.map(it=>it.link), ...(state.seen[src.id+"_links"]||[])].slice(0,400);
    }
    total += fresh.length;
    if(fresh.length){
      sections.push(`### ${src.name} ｜ 挂钩：${src.hooks.join(" · ")}\n` +
        fresh.map(it=>`- **${it.date?fmtDate(it.date):"日期未标注"}** [${it.title}](${it.link})` +
          (it.desc?`\n  > ${it.desc}`:"")).join("\n"));
    }else{
      sections.push(`### ${src.name}\n> 无新条目`);
    }
  }

  state.lastRun = new Date().toISOString();
  saveState(state);

  const md = `# 每日抓取 · ${today}

> 生成：scripts/fetch_news.mjs（无人值守，零依赖）· 回看窗口：${fmtDate(cutoff)} 之后 · 新条目 ${total} 条
> 框架挂钩由源配置静态标注；「框架影响分析」由当日分析任务补写在本文件末尾。

${sections.join("\n\n")}
${errors.length?`\n> 源错误：${errors.join("；")}\n`:""}
## 待分析（给当日任务的检查单）

对照 \`docs/预测框架.md\` 的校准钩子逐条过：
1. **A1 时程 / A2 算力 / A5 ECI** —— 有无新的实测读数（倍增天数、ECI、训练算力）？只接受一手明确数字，并记录「源 + 日期 + 数值」。
2. **E1/E2/E3 RSI 链路** —— 无人工研究任务率、AI 主导研发占比、完全自主研发是否破零？
3. **F1 验证闸门** —— 可验证域 vs 判断域的剪刀差有没有新证据？
4. **F2/F3/F4** —— 责任保险、主权算力基金、再分配立法的里程碑。
5. **外部预测对照** —— AIFP/FRI/Metaculus 的新时间线估计；与 SAR 2027-07 中位数的分歧。
6. **校准日历** —— 是否到点（见预测框架 §14.1）？到点则先打分再谈更新。
`;
  const out = path.join(JDIR, `${today}.md`);
  if(!existsSync(out)) writeFileSync(out, md);
  else console.log("(今天已有 digest，仅更新状态)");
  console.log(`[fetch_news] 新条目 ${total} 条 → docs/journal/${today}.md` + (errors.length? `（${errors.length} 个源失败）`:""));
  if(total===0 && !existsSync(out)) console.log("无新内容。");
}

main().catch(e=>{ console.error("[fetch_news] FAIL:", e.message); process.exit(1); });
