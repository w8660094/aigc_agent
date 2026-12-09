"use strict";

const controls = document.querySelector(".study-controls");
const records = [...document.querySelectorAll(".paper-record")];
const buttons = [...document.querySelectorAll("[data-filter]")];
const search = document.querySelector("#paper-search");
const count = document.querySelector("#paper-count");
const empty = document.querySelector("#empty-studies");
const searchable = new Map(records.map(record => [record, record.textContent.toLowerCase()]));
let selected = "全部";

function updateList() {
  const terms = search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
  let visible = 0;
  for (const record of records) {
    const relatedModalities = record.dataset.relatedModalities?.split(" ") ?? [];
    const categoryMatches = selected === "全部" || record.dataset.modality === selected || relatedModalities.includes(selected);
    record.hidden = !(categoryMatches && terms.every(term => searchable.get(record).includes(term)));
    if (!record.hidden) visible += 1;
  }
  for (const button of buttons) {
    button.setAttribute("aria-pressed", String(selected === button.dataset.filter));
  }
  count.textContent = `显示 ${visible} / ${records.length} 篇`;
  empty.hidden = visible !== 0;
}

function revealLinkedPaper() {
  let id;
  try {
    id = decodeURIComponent(location.hash.slice(1));
  } catch {
    return;
  }
  const paper = document.getElementById(id);
  if (!paper?.classList.contains("paper-record")) return;
  if (paper.hidden) {
    selected = "全部";
    search.value = "";
    updateList();
  }
  paper.open = true;
  paper.scrollIntoView({block: "start"});
}

for (const button of buttons) {
  button.addEventListener("click", () => {
    selected = button.dataset.filter;
    updateList();
  });
}
search.addEventListener("input", updateList);
window.addEventListener("hashchange", revealLinkedPaper);
document.addEventListener("click", event => {
  const link = event.target.closest('a[href^="#"]');
  if (link && link.getAttribute("href") === location.hash) revealLinkedPaper();
});

let printState;
window.addEventListener("beforeprint", () => {
  printState = records.map(record => ({open:record.open, hidden:record.hidden}));
  for (const record of records) {
    record.hidden = false;
    record.open = true;
  }
});
window.addEventListener("afterprint", () => {
  if (!printState) return;
  records.forEach((record, index) => Object.assign(record, printState[index]));
  printState = undefined;
});
controls.hidden = false;
count.hidden = false;
updateList();
revealLinkedPaper();
