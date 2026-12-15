"use strict";

const $ = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const number = n => n.toLocaleString("en-US");
const token = location.hash.slice(1);
const caseID = "v2oYZJ7Exo";
const frame = document.querySelector("iframe");
let info, selected, source, preview, result;

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}
function status(message="", error=false) {
  $("progress").textContent = message;
  $("progress").dataset.error = String(error);
  $("progress").hidden = !message;
}
async function request(action, data={}) {
  const response = await fetch("/api/" + action, {
    method:"POST", headers:{"Content-Type":"application/json", "X-ReviewMap":token},
    body:JSON.stringify(data)
  });
  const payload = await response.json();
  if (!response.ok && payload.files) {
    offerRun("save-invalid",payload.files);
    $("invalid").hidden = false;
  }
  if (!response.ok) throw new Error(payload.error || "Could not complete this step.");
  return payload;
}
async function run(message, callback) {
  if ($("app").inert) return;
  $("app").inert = true;
  status(message);
  try {
    await callback();
    status();
  } catch (error) {
    status(error instanceof TypeError && error.message.includes("fetch")
      ? "The local session is unavailable. Check that gui.py is still running."
      : error.message, true);
  } finally {
    $("app").inert = false;
  }
}
function save(name, text, type) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], {type}));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}
function offerRun(id, files) {
  const button = $(id);
  button.hidden = !files;
  button.onclick = files ? () => save("reviewmap-run.json",JSON.stringify(files,null,2),"application/json") : null;
}
function showPage(name) {
  $("home").hidden = name !== "home";
  $("preview").hidden = name !== "preview";
  status();
  window.scrollTo(0, 0);
}

// Study data and paper selection
for (const tab of all(".source")) {
  tab.onclick = () => {
    for (const option of all(".source")) {
      const active = tab === option;
      option.setAttribute("aria-pressed", String(active));
      $(option.dataset.source).hidden = !active;
    }
    status();
  };
}
function selectStudy(paper) {
  selected = paper;
  $("case").hidden = paper.paper_id !== caseID;
  $("study-caption").textContent = paper.paper_id === caseID
    ? "Start with the split vote in Appendix G or choose another paper."
    : "Inspect the original comments, three model votes and panel labels.";
  $("study-title").textContent = paper.title;
  $("study-id").textContent = (paper.paper_id === caseID ? "Appendix G  ·  " : "ICLR 2026  ·  ") + paper.paper_id;
  $("lookup").hidden = true;
  $("search").value = "";
}
$("browse").onclick = () => {
  $("lookup").hidden = !$("lookup").hidden;
  if (!$("lookup").hidden) {
    $("search").oninput();
    $("search").focus();
  }
};
$("search").oninput = () => {
  const query = $("search").value.toLowerCase().trim();
  const matches = info.study.filter(p => (p.title + " " + p.paper_id).toLowerCase().includes(query));
  const list = $("matches");
  list.replaceChildren();
  if (!matches.length) list.append(element("small","No matching paper. Try part of the title."));
  for (const p of matches) {
    const button = element("button", p.title);
    button.append(element("small",p.paper_id));
    button.onclick = () => selectStudy(p);
    list.append(button);
  }
};
$("inspect").onclick = () => run("Checking votes against the stored labels…", async () => {
  openViews(await request("study",{paper_id:selected.paper_id}));
});
$("reproduce").onclick = () => run("Rebuilding the study from the saved runs…", async () => {
  $("stats").hidden = true;
  const start = Date.now();
  const timer = setInterval(() => {
    $("elapsed").textContent = Math.floor((Date.now()-start)/1000) + " s";
  }, 1000);
  let summary;
  try {
    summary = await request("reproduce");
  } finally {
    clearInterval(timer);
    $("elapsed").textContent = "";
  }
  const {papers,comments,reviews,acts,zero_cal,dev_comments,final_act_agreement_percent} = summary;
  const stats = $("stats");
  stats.replaceChildren(
    element("h3","Study checks passed · " + papers + " papers"),
    element("p",number(comments) + " comments across " + number(reviews) + " reviews"),
    element("p",number(acts.ASM) + " ASM  ·  " + number(acts.CAL) + " CAL  ·  " + number(acts.FLAG) + " FLAG"),
    element("p",zero_cal + " reviews with no panel-coded CAL (" + (100*zero_cal/reviews).toFixed(1) + "%)"),
    element("p",final_act_agreement_percent.toFixed(2) + "% act agreement across header settings"),
    element("p",dev_comments + " development comments checked")
  );
  const download = element("button","Save summary ↓");
  download.className = "plain";
  download.onclick = () => save("reviewmap-study.json",JSON.stringify(summary,null,2),"application/json");
  stats.append(download);
  stats.hidden = false;
  stats.scrollIntoView({block:"nearest"});
});

// New data. Public ICLR records keep their native IDs. Pasted text uses the general adapter.
$("year").onchange = () => { $("forum").value = ""; };
$("reset-year").onclick = () => {
  $("year").value = "2024";
  $("forum").value = "U0P622bfUN";
};
$("fetch-paper").onclick = () => run("Reading the public ICLR snapshot…", async () => {
  const input = await request("iclr",{year:$("year").value,forum_id:$("forum").value});
  await prepare(input);
});
$("demo").onclick = () => run("Opening the saved example…", () => prepare({kind:"demo"}));
function addReview() {
  const review = $("review-template").content.firstElementChild.cloneNode(true);
  const taken = all(".who").map(node => node.value);
  let index = 1;
  while (taken.includes("R"+index)) index++;
  review.querySelector(".who").value = "R"+index;
  review.querySelector("button").onclick = () => {
    review.remove();
    if (!$("reviews").childElementCount) addReview();
  };
  $("reviews").append(review);
  return review;
}
$("add").onclick = () => addReview().querySelector(".text").focus();
$("fill").onclick = () => {
  if ([$("name"),$("abstract"),...all(".text,.score,.confidence")].some(n => n.value)
      && !window.confirm("Replace the current paper and reviews with the fictional example?")) return;
  $("pid").value = "example";
  $("name").value = "A small example of dataset deduplication";
  $("abstract").value = "Our method removes repeated examples from the training set. It improves held-out accuracy by two percentage points.";
  $("reviews").replaceChildren();
  const row = addReview();
  row.querySelector(".score").value = "6";
  row.querySelector(".confidence").value = "3";
  row.querySelector(".text").value = "Strengths\nThe held-out experiment supports the reported accuracy improvement.\n\nWeaknesses\nThe improvement is too small to change how practitioners build datasets.";
};
$("custom").onsubmit = event => {
  event.preventDefault();
  const rating = field => field.value === "" ? null : field.valueAsNumber;
  const reviews = all(".review").map(row => ({
    reviewer_id:row.querySelector(".who").value.trim(),
    score:rating(row.querySelector(".score")),
    confidence:rating(row.querySelector(".confidence")),
    sections:{Review:row.querySelector(".text").value}
  }));
  const record = {paper_id:$("pid").value.trim(),title:$("name").value,abstract:$("abstract").value,reviews};
  run("Splitting the review text locally…", () => prepare({kind:"custom",record}));
};

// One assignment per segment. The server checks the resulting rows against the prompt IDs.
const choices = [
  ["Choose a label…",""],
  ["ASM · Claim","ASM|yes|no|NA"],
  ["ASM · Standard","ASM|no|yes|NA"],
  ["ASM · Both","ASM|yes|yes|NA"],
  ["CAL · Grounded","CAL|NA|NA|yes"],
  ["CAL · Ungrounded","CAL|NA|NA|no"],
  ["FLAG · Unclear","FLAG|NA|NA|NA"]
];
function updateCount() {
  const count = all(".coding").filter(node => node.value).length;
  $("coded").textContent = count + " / " + preview.comments.length + " labeled";
}
function drawComments() {
  const rows = preview.comments;
  const sensitive = /^\s*[-*#_ ]*(?:(?:overall )?(?:score|rating|recommendation|confidence)\b|summary\b|confidential\b|private (?:notes?|comments?)\b|comments? (?:to|for) (?:the )?(?:ac|chair|editor)\b)/im;
  $("sensitive").hidden = !rows.some(r => sensitive.test(r.comment_text));
  const n = new Set(rows.map(r => r.reviewer_id)).size;
  $("preview-title").textContent = preview.title;
  $("total").textContent = n + (n===1?" review":" reviews") + " · " + rows.length +
    (rows.length===1?" comment":" comments");
  $("comments").replaceChildren();
  for (const row of rows) {
    const line = document.createElement("div");
    line.className = "comment";
    const label = row.reviewer_id.replace(/^Reviewer_/,"") + " / " + row.comment_id + " · " + row.comment_section;
    const select = document.createElement("select");
    select.className = "coding";
    select.setAttribute("aria-label",label);
    select.addEventListener("change",updateCount);
    for (const [name,fields] of choices) select.add(new Option(name,fields));
    const note = document.createElement("input");
    note.placeholder = "Evidence or coding note (optional)";
    note.setAttribute("aria-label","Evidence for " + label);
    note.className = "evidence";
    line.append(element("small",label),element("p",row.comment_text),select,note);
    $("comments").append(line);
  }
  $("comments").scrollTop = 0;
  updateCount();
}
function configureMethod(preferred) {
  const method = $("method");
  method.replaceChildren();
  if (source.kind === "demo" && $("headers").checked) method.add(new Option("Inspect the saved reply","saved"));
  if (info.model) method.add(new Option("Run the connected model","api"));
  method.add(new Option("Paste a chat reply","chat"));
  method.add(new Option("Label by hand","manual"));
  if (Array.from(method.options).some(o => o.value === preferred)) method.value = preferred;
  method.onchange();
}
$("method").onchange = () => {
  const mode = $("method").value;
  for (const id of ["saved","api","chat","manual"]) $(id).hidden = id !== mode;
  for (const node of all(".coding,.evidence")) node.hidden = mode !== "manual";
  $("coded").hidden = mode !== "manual";
  $("prompt-view").hidden = mode === "saved" || mode === "manual";
  $("connect").hidden = !!info.model || mode === "saved";
  $("confirm").checked = false;
  $("use-api").disabled = true;
  $("invalid").hidden = true;
  offerRun("save-invalid",null);
  status();
};
async function prepare(input) {
  const headers = input.kind === "demo" ? "include" : "remove";
  preview = await request("prepare",{source:input,headers});
  source = input;
  $("headers").checked = headers === "include";
  $("reply").value = "";
  $("prompt").value = preview.prompt;
  $("prompt-view").open = false;
  drawComments();
  configureMethod();
  showPage("preview");
}
const headerSetting = () => $("headers").checked ? "include" : "remove";
$("headers").onchange = () => {
  if ($("reply").value && !window.confirm("Changing the prompt clears the pasted reply. Continue?")) {
    $("headers").checked = !$("headers").checked;
    return;
  }
  run("Updating the prompt…", async () => {
    try {
      preview = await request("prepare",{source,headers:headerSetting()});
    } catch (error) {
      $("headers").checked = !$("headers").checked;
      throw error;
    }
    $("reply").value = "";
    $("prompt").value = preview.prompt;
    configureMethod($("method").value);
  });
};
$("edit").onclick = () => {
  if (($("reply").value || all(".coding,.evidence").some(n => n.value))
      && !window.confirm("Return to sources and discard the current reply or hand labels?")) return;
  showPage("home");
};
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(preview.prompt);
    $("copy").textContent = "Copied ✓";
    setTimeout(() => { $("copy").textContent = "Copy prompt"; },2000);
  } catch {
    $("prompt-view").open = true;
    $("prompt").select();
    status("Press Ctrl+C or ⌘C to copy the selected prompt.");
  }
};
$("save-prompt").onclick = () => save("reviewmap-prompt.txt",preview.prompt,"text/plain");
$("confirm").onchange = () => { $("use-api").disabled = !$("confirm").checked; };
function classify(mode,answer) {
  return run(mode === "api" ? "Waiting for the model…" : "Checking comment IDs and attributes…", async () => {
    const data = {source,headers:headerSetting(),mode,answer,confirmed:$("confirm").checked};
    $("invalid").hidden = true;
    $("confirm").checked = false;
    $("use-api").disabled = true;
    openViews(await request("classify",data));
  });
}
$("use-demo").onclick = () => classify("demo");
$("use-chat").onclick = () => classify("chat",$("reply").value);
$("use-api").onclick = () => classify("api");
$("use-manual").onclick = () => {
  const selects = all(".coding");
  const missing = selects.find(s => !s.value);
  if (missing) {
    missing.focus();
    status("Choose a label for each comment before opening the three views.",true);
    return;
  }
  const notes = all(".evidence");
  const rows = selects.map((s,i) => "|" + preview.comments[i].id + "|" + s.value + "| " +
    notes[i].value.replaceAll("|","\\|") + " |");
  classify("manual",["|comment_id|code|claim_relevant|standard_relevant|grounded|note|", ...rows].join("\n"));
};

// The iframe also works as a standalone file. Notes are downloaded from the inspector.
function openViews(data) {
  result = data;
  offerRun("save-run",data.files);
  // Only the study case has an external link to the original public discussion.
  for (const flag of ["allow-popups","allow-popups-to-escape-sandbox"]) {
    frame.sandbox.toggle(flag,data.appendix_g === true);
  }
  frame.srcdoc = data.html;
  $("app").hidden = true;
  $("output").hidden = false;
  window.scrollTo(0,0);
}
$("labels").onclick = () => save("reviewmap-labels.json",JSON.stringify(result.paper,null,2),"application/json");
$("portable").onclick = () => save("reviewmap.html",result.html,"text/html");
$("back").onclick = () => {
  if (!window.confirm("Leave the three views? Use Save notes first to keep any edits.")) return;
  $("output").hidden = true;
  $("app").hidden = false;
  frame.removeAttribute("srcdoc");
  result = null;
  offerRun("save-run",null);
};
run("Opening the study index…", async () => {
  info = await request("info");
  selectStudy(info.study.find(p => p.paper_id===caseID));
  for (const y of info.years.reverse()) $("year").add(new Option(String(y),String(y)));
  $("reset-year").click();
  if (info.model) {
    $("model-name").textContent = info.model.name;
    $("endpoint").textContent = info.model.url + (info.model.retry ? " · One format retry enabled" : "") +
      (info.model.schema ? " · JSON Schema output" : "");
  }
  addReview();
});
