// A reminder changes only the work budget, never the geographic hypothesis.
export function createFinalizationReminder({send,active,onAccepted=()=>{},onRejected=()=>{}}){
  let sent=false;
  return async reason=>{
    if(sent||!active())return false;
    sent=true;
    try{
      await send(`调查预算提醒：${reason}。请停止重复检索，优先用本轮已有证据完成最终结构化结论。最多补做一个真正能区分候选的工具调用；证据不足则明确未知并保留限制，不能为交付而编造拍摄点。`);
      onAccepted();return true;
    }catch{onRejected();return false;}
  };
}
