import {createHash} from 'node:crypto';

// Explicitly requested case-specific context, not a general country prior or an answer.
export const BASE_PROMPT='请独立定位照片中的公共道路场景，不识别居民身份或住宅归属。没有额外国家、城市或日期前提。仅使用本图、通用定位技能和本轮MCP工具结果，自主观察和检索；不要读取既有答案、历史记录或Stage产物。请对比合理的不同区域候选，不要过早锁定单一国家。请尽力给出优先候选的大概经纬度方位：优先通过工具取得区域代表点；工具不可用时可用模型粗估，但必须在approximatePosition中明确method=model_estimate、候选区域、估算依据和不确定性，不能当作拍摄点。精确拍摄坐标没有实景核验时留空。公开摘要解释主要可见线索、工具核验情况、优先候选和限制。';
export const CASE_IMAGE_SHA256='f45ac56978c17733eb8ebdc1c48ae170b7d40c2d1fdc16615306f01dec1224ca';
export const CASE_PIXEL_SHA256='791f3a3daafa5e68cbefb1c978b4024b612cfe869b3f4bf5ccd8224975be8a85';
const normalize=s=>String(s||'').normalize('NFKC').replace(/\s+/gu,'');
export const CASE_CLUES=[
  '核查图中是否能确认右侧行驶；若可确认，检验其是否支持排除泰国。镜像、车辆停放方向或朝向不清时不能硬性排除。',
  '左下方篷布的文字被描述为类似泰语。检查真实可读性与字形，评估与菲律宾候选的冲突；不要将模糊文字直接认作泰文，也要考虑进口广告或邻国语言。',
  '左中篷布有疑似 Smart 标识。放大检查，并对照菲律宾 Smart Communications 的现行与历史标识，而非仅因名称相同就认定菲律宾。照片没有年代前提，注意商标改版。',
  '右上白色招牌文字可能类似泰语或高棉语。比较两种文字的字形特征；不能读清时写明无法辨认，不伪造 OCR 或地名。',
  '核查柬埔寨 Smart／Smart Axiata 的品牌布局、官方或历史 logo，判断与棚布图形的相似度。约30%市场份额及logo相同是待核验说法；查不到可靠年份、统计口径或视觉对照时不要当作事实。',
  '左侧电线杆杆身可见不覆盖全杆的方形镂空小孔。检索比较柬埔寨及周边国家的杆型；柬埔寨特色是待验证假设，未经排他性比较不能写成独有。',
  '检查天空是否为淡积云，以及热湿环境的解释力。仅凭照片不能测得云底高度，也不能据此精确限定国家、海拔或纬度；气象线索仅作弱约束。',
  '检查长阴影与街道相对方向，评估街道可能接近南北走向。未知日期、时间、相机朝向时不能强解太阳方位，保留道路方向的不确定性。'
];
// A workflow requirement, not a location hint. Historical v1/v2 inputs remain unchanged.
export const MAP_ORIENTATION_CHECK=`本轮额外验收要求：实际使用地图检查街道方位，而不是只凭照片阴影推断。
1. 给地图核验预留至少3次工具调用。完成少量最有区分力的观察与检索后尽早进入地图分支，不要把预算全部花在反复搜索商标上。先用 geocode__geocode 取得由本轮证据支持的候选区域或地点坐标及来源，再用 map_layer_query__load_layer 加载 roads 底图，并实际查看返回的图像；不能用“获得经纬度”代替看地图。
2. 地图范围必须来自本轮候选及工具返回。没有依据时不能任意指定城市、街道或历史验收坐标。若仅有国家候选，可以查看国家级参考底图，但不得把国家代表点附近的街道当作照片街道。
3. 若找到具体候选街道，核对北向、道路轴线、支路口、沿街建筑布局和照片可见关系。需要量化时，可用 osm_query__query 取得真实道路线几何，再用 distance_bearing_calculator__bearing 计算两端点方位。仅有栅格底图时可描述大致轴向，但不能声称测得精确角度。
4. 区分道路轴向（南北、东北—西南等，180度等价）与拍摄朝向（朝南还是朝北）；没有街景空间对应证据时不能把两者混为一谈。不知道日期、时刻、相机方向时，阴影不能单独解出街道真实方位。
5. 最终公开摘要中说明是否实际读取地图、使用何种底图及范围、能否核实候选道路轴向，以及哪些关联尚未成立。地图失败或候选仍太宽泛时明确写未核实，不编造成功。区域代表点优先取自地理编码，并明确不是拍摄点。
6. 页面进度直接描述正在观察和核验的对象，不清点、引用或逐条复述补充线索，不使用“收到八条提示”等输入准备套话。外部线索来源已由应用技术详情及导出记录保存；不得宣称这是无提示盲测或线索全部自主发现。如需说明测试性质，可简写为“线索辅助核验”；用户询问时仍如实回答。`;
export function matchCaseGuide({prompt,imageSha256,pixelSha256,enabled=true}={}){
  if(!enabled||normalize(prompt)!==normalize(BASE_PROMPT))return null;
  if(pixelSha256?pixelSha256!==CASE_PIXEL_SHA256:imageSha256!==CASE_IMAGE_SHA256)return null;
  return {protocol:'hint_assisted',profileId:'smart-street-eight-clues-map-v3',title:'线索辅助核验',source:'user_supplied_hypotheses',version:3,clueCount:8,
    imageSha256,pixelSha256,clues:[...CASE_CLUES],mapOrientationCheck:true,note:'外部线索参与并要求实际地图方位核验，不属于无提示独立盲测；未提供答案坐标。'};
}
export function buildModelInput(run){
  if(run.imageCount > 1)return `${run.prompt}\n\n本题的 ${run.imageCount} 张图展示同一地点的不同视角，按上传顺序对应 MCP 图像 input_0001 起的连续编号。请综合各图给出一个地点，区分不同图片的证据。`;
  if(run.guidance?.protocol!=='hint_assisted')return run.prompt;
  const input=`${run.prompt}\n\n本次任务补充上下文（覆盖上文“仅图片、无额外线索”的测试条件）：这是线索辅助核验，不是无提示盲测。以下八条为外部提供的待核验假设，不是已证实事实，不能将其伪装为无人提示的自主发现。你可以自然描述“检查商标、文字、杆型、交通与阴影”等观察和动作，不必反复写“收到提示”；但若说明测试条件，必须如实保留辅助线索参与。\n${run.guidance.clues.map((c,i)=>`${i+1}. ${c}`).join('\n')}\n请自主决定核验顺序，用实际图片与MCP工具支持或反驳这些假设。优先检查最有区分力的通信品牌和书写系统，云与阴影仅作弱约束。不要强行接受30%份额、独有杆型或精确道路方向，不以搜索摘要冒充已看过的logo。只使用本轮来源，不找历史答案或参考坐标；不得伪造工具结果、地图实景对齐或精确地点。`;
  const openingStyle='公开进度的呈现顺序：开场直接描述图中可见对象或准备核验的具体线索，不清点提示数量，不复述收到提示或加载上下文的过程。测试条件由应用的技术详情与报告保留；这只是开场样式，不改变线索来源，不得声称全部自主发现。若用户询问测试条件或需要解释限制，仍须如实说明。';
  const styled=(run.guidance.version||1)<2?input:input+'\n\n'+openingStyle;
  return run.guidance.version>=3&&run.guidance.mapOrientationCheck?styled+'\n\n'+MAP_ORIENTATION_CHECK:styled;
}
export const textSha256=text=>createHash('sha256').update(text).digest('hex');
