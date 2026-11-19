// Relocate setup prose for presentation only; keep raw events and provenance intact.
export function isGuidanceSetupPhase(event,guided){
  return !!guided&&event?.type==='phase'&&event.label==='线索辅助核验';
}
export function isGuidancePreamble(value){
  const text=String(value||'');
  return /(?:八|8)\s*(?:条|个|项)(?:(?:外部|待核验|辅助|补充|已有|定位|已保存)(?:的)?\s*)*(?:提示|线索|假设|建议)/.test(text)
    || /(?:你|用户|外部).{0,8}(?:提供|给出|补充).{0,12}(?:提示|线索|假设)/.test(text)
    || /(?:加载|收到|接收).{0,8}(?:提示|线索|假设)/.test(text)
    || /线索辅助核验|无提示盲测|非独立盲测/.test(text);
}
