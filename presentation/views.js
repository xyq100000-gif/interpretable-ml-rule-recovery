const state={page:'recovery',source:'proxy',scenario:'reference',null:'null_wide',rho:900,copy:-1,regime:'shifted',law:'dense'};
const brand=()=>T('Rule recovery','规则恢复');
const tabs=()=>[['recovery',T('Identification','变量识别')],['risk',T('Proxy drift','代理变化')],['null',T('Leakage test','泄漏检验')],['route',T('Error propagation','误差传播')],['confirm',T('New simulations','新模拟检验')]];
const subtitle=()=>T('Interpretable ML  /  Synthetic experiments','可解释机器学习  /  合成实验');
const footer=()=>T('Generated data with known equations. Each primary setting uses 100 simulations and four outer folds. The follow-up uses 200 new training and test splits.','已知真实公式的合成数据。每个主情景含 100 次模拟和 4 个外折。后续每个情景另用 200 个独立训练与测试划分。');
const labels=()=>({reference:T('Reference','参照'),wide:T('512 variables','512 列'),noise:T('Noisy','高噪声'),wide_noise:T('Wide + noisy','宽表加噪声'),proxy:T('Near copies','近似副本'),copies:T('Exact copies','完全副本')});
const source=()=>options('source',T('During training','训练时'),[['proxy',T('Near copies · ρ = 0.999','近似副本 · ρ = 0.999')],['copies',T('Exact copies · ρ = 1','完全副本 · ρ = 1')]]);
const g=k=>D.summary.find(r=>r.scenario===k);
const fields=k=>D.support.filter(r=>r.scenario===k);
const jitter=(a,b)=>'['+signed(100*a,2)+', '+signed(100*b,2)+']';
function recovery(){
 const k=state.source,r=g(k),j=D.joint.find(a=>a.scenario===k),h=fields(k);
 const n=j.fits,miss=sum(h.filter(a=>a.missing>0).map(a=>a.fits)),extra=j.high_wrong_support-miss;
 const right=n-j.high_wrong_support;
 const colors=['var(--accent)','var(--alt)','#c88138'];
 const graphic='<div class="matrix" role="img" aria-label="'+T('400 outer fits grouped by variable recovery','400 个拟合按变量识别情况分类')+'">'+Array.from({length:n},(_,i)=>'<i style="background:'+colors[i<right?0:i<right+extra?1:2]+'"></i>').join('')+'</div>';
 const s=D.transport.find(a=>a.scenario===k&&a.metric==='formula_mae');
 downloadRows=h;
 return intro(T('01   /   Prediction and identification','01   /   预测与识别'),T('High test scores can hide a different equation','测试得分很高，找回的却可能是另一条公式'),T('The true score uses two variables. Give the model a substitute for each one and check which variables it uses. Every square below represents one held-out fit.','真实得分只依赖两个变量。给每个变量加一个替代项，再看模型究竟选了谁。下方每个方格代表一次外折拟合。'))+
 tools(source())+
 layout(panel(heading(T('Which variables did the model select?','模型选对了变量吗？'),exportLink())+stats(stat(T('Held-out R² ≥ 0.95','留出 R² ≥ 0.95'),j.high_r2+' / '+n,T('Outer fits','外折拟合')),stat(T('Different variable set','变量集合有误'),pct(j.high_wrong_support/n),j.high_wrong_support+T(' fits',' 次拟合'),'accent'),stat(T('Mean out-of-fold R²','平均折外 R²'),fmt(r.formula_r2,4),T('100 datasets','100 组合成数据')))+
 graphic+table([T('Variable set','变量集合'),T('Fits','拟合次数'),T('Share','占比')],[[T('Both originals only','只用两个真变量'),right,pct(right/n)],[T('Both plus an extra term','保留两项，多选一项'),extra,pct(extra/n)],[T('Missing at least one original','漏掉至少一个真变量'),miss,pct(miss/n)]].map((a,i)=>['<span style="color:'+colors[i]+'">■</span> '+a[0],a[1],a[2]]))+
 cap(T('Four fits per dataset share training cases. Squares are grouped by outcome. R² in the first column is evaluated fold by fold, while the mean uses all out-of-fold predictions per dataset.','每组合成数据的四折训练集有重叠，方格按结果归类。首项 R² 逐折计算，平均值则先汇总每份数据的折外预测。'))),
 panel(heading(T('Why the names matter','变量名为什么重要？'))+
 '<p class="small">'+T('True equation before independent score noise','加入独立噪声前的真实公式')+'</p><div class="eq">y = 4 + 7z₇ − 3z₈</div>'+
 '<p>'+T('After combining copies with their original variables, every fitted equation recovers the two family coefficients. That diagnostic assumes we know which variables belong together.','把每个副本和原变量归为同一组并合并系数后，所有拟合都恢复了两组系数。这个诊断依赖已知的变量对应关系。')+'</p>'+divider+
 '<h3>'+T('Replace copies with unrelated noise','将副本替换为无关噪声')+'</h3>'+
 stats(stat(T('Original MAE','原始 MAE'),fmt(s.ordinary,3)),stat(T('After shift','变化后 MAE'),fmt(s.shifted,3),'','bad'))+
 note(T('Only held-out substitute values change. Original predictors, outcomes and fitted coefficients stay fixed. Lower mean absolute error (MAE) is better.','只替换留出数据中的副本，真实变量、结果和拟合系数全部保持不变。平均绝对误差（MAE）越低越好。'))))+
 panel(heading(T('All six settings','全部六种情景'))+table([T('Setting','情景'),T('Predictors','列数'),T('Mean R²','平均 R²'),T('Original terms','真变量命中'),T('Exact formula','原公式命中'),T('Grouped formula','分组后命中')],D.summary.map(a=>[labels()[a.scenario],a.p,fmt(a.formula_r2,4),pct(a.formula_support_hit),pct(a.formula_exact),pct(a.formula_family_exact)]),D.summary.findIndex(a=>a.scenario===k))+
 cap(T('A formula match requires the exact variables, signed coefficients and intercept. Only exact copies are interchangeable by construction.','原公式命中需变量、带符号系数和截距全部正确。只有完全副本在构造中可以任意互换。')));
}
function expected(k,rho){return sum(fields(k).map(a=>a.fits*Math.sqrt((2/Math.PI)*(1+2*(1-rho)*a.energy))))/400}
function chartRisk(){
 const rho=state.rho/1000;
 const m=expected(state.source,rho);
 return '<div class="spread"><span class="value">ρ = '+fmt(rho,3)+'</span><span>'+T('Expected MAE ','期望 MAE ')+'<b class="value">'+fmt(m,3)+'</b></span></div>';
}
function riskPlot(){
 const series=['proxy','copies'].map((k,j)=>({label:labels()[k],color:j?'var(--alt)':'var(--accent)',values:Array.from({length:101},(_,i)=>expected(k,i/100))}));
 return trend(T('Expected absolute error by correlation','相关性变化与期望绝对误差'),Array.from({length:101},(_,i)=>i%20===0?fmt(i/100,1):null),series,0,6,x=>fmt(x,1),state.rho/10,3,false);
}
function risk(){
 const q=D.examples.copies.formula;
 downloadRows=D.risk;
 const evaluate=rule=>rule.intercept+sum(Object.entries(rule.coefficients).map(([f,c])=>c*(f==='x001'?state.copy:1)));
 const a=evaluate(q.true),b=evaluate(q.estimated);
 return intro(T('02   /   Dependence stress test','02   /   依赖关系压力测试'),T('What if the copy stops tracking its original?','副本不再跟随原变量时会怎样？'),T('Move the test-time correlation without changing the fitted equations. The left calculation averages expected absolute errors for the 400 equations per setting. The worked example uses a single exact-copy fit.','改变测试时的相关性，保持公式不变。左侧计算每种情景下 400 个公式的期望绝对误差均值，右侧举例展示一个完全副本拟合。'))+
 layout(panel(heading(T('Population risk','总体风险'),exportLink())+divider+tools(source())+
 '<div id="riskValue" aria-live="polite">'+chartRisk()+'</div><input id="rho" type="range" min="0" max="1000" step="1" value="'+state.rho+'" aria-label="'+T('Test correlation','测试相关性')+'">'+
 '<div id="driftPlot">'+riskPlot()+'</div>'+
 cap(T('Horizontal axis shows the new correlation. For each fitted equation, MAE is √[2(1 + 2(1 − ρ)E)/π], where E sums squared coefficients on substitute columns. This requires family recovery and Gaussian inputs.','横轴为新的相关系数。每个公式的 MAE 是 √[2(1 + 2(1 − ρ)E)/π]，其中 E 是副本系数的平方和。计算要求按组正确恢复、输入为高斯分布。'))),
 panel(heading(T('Change just one input','只改变一个输入'))+
 cap(T('First dataset, first fold of the exact-copy experiment. Both originals equal one in this constructed input.','完全副本实验中首份数据的第一折。设两个真变量的值均为 1。'))+
 '<span class="labeltext">'+T('True equation','真实公式')+'</span><div class="eq">4 + 7 x002 − 3 <u>x003</u></div>'+
 '<span class="labeltext">'+T('Fitted equation','拟合公式')+'</span><div class="eq">4 + 7 x002 − 3 <u>x001</u></div>'+
 options('copy',T('Set the copy x001','设定副本 x001'),[-2,-1,0,1,2].map(x=>[x,x]))+
 stats(stat(T('True score','真实值'),a),stat(T('Prediction','预测值'),b,'','accent'))+
 note(T('At x001 = 1 the two equations agree. A change in the copy alone moves the prediction by ','当 x001 = 1 时两个公式相同。当前仅改变副本使预测偏移 ')+fmt(Math.abs(b-a),0)+T(' units. The example omits outcome noise.',' 个单位。示例不含结果噪声。'))))+
 panel(heading(T('Finite test samples and analytic expectations','留出样本与解析期望'))+
 table([T('Training','训练情景'),T('Test ρ','测试 ρ'),T('Empirical MAE','实测 MAE'),T('Expected MAE','期望 MAE')],['proxy','copies'].flatMap(k=>{const s=D.transport.find(a=>a.scenario===k&&a.metric==='formula_mae'),v=k==='proxy'?.999:1;return [[labels()[k],v,fmt(s.ordinary,4),fmt(expected(k,v),4)],[labels()[k],0,fmt(s.shifted,4),fmt(expected(k,0),4)]]}))+
 cap(T('The slider changes the model-based expectation. Only the training correlation and complete disruption were evaluated on the original test rows.','滑块改变按模型计算的期望。主实验留出数据只评估原始相关性与完全解除相关性。')));
}
function enhance(){
 if(state.page==='risk')$('rho').oninput=e=>{state.rho=Number(e.target.value);$('riskValue').innerHTML=chartRisk();$('driftPlot').innerHTML=riskPlot()};
}
function negative(){
 const r=D.leakage.filter(a=>a.scenario===state.null);
 const get=k=>r.find(a=>a.protocol===k),nest=get('nested'),bad=get('global_reuse_k');
 const defs={nested:T('Fully nested','完全嵌套'),local_k9:T('Fold-local, k = 9','折内处理，k = 9'),global_scale_k9:T('Global scaling only, k = 9','仅全局标准化，k = 9'),global_screen_k9:T('Global screening only, k = 9','仅全局筛选，k = 9'),global_both_k9:T('Global preprocessing, k = 9','全局处理，k = 9'),local_reuse_k:T('Local, reuse k score','折内处理，复用调参分数'),global_reuse_k:T('Global, reuse k score','全局处理，复用调参分数')};
 downloadRows=r;
 return intro(T('03   /   Negative control','03   /   负对照'),T('Can a classifier learn random labels?','随机标签也能被预测吗？'),T('Each of the four classes has probability 25% and is independent of all predictors. Each procedure sees the same test cases. A repeatable advantage over chance here signals a problem with evaluation.','四个标签各有 25% 概率，和所有输入独立。各方法用完全相同的测试行。此时若持续高于随机水平，就需要检查评估流程。'))+
 tools(options('null',T('Available predictors','输入维度'),[['null','16'],['null_wide','512']]))+
 layout(panel(heading(T('Apparent test accuracy','表面测试准确率'),exportLink())+stats(stat(T('Nested','完全嵌套'),pct(nest.accuracy),'','accent'),stat(T('Global + reuse','全局加复用'),pct(bad.accuracy),'','bad'),stat(T('Difference','差值'),signed(bad.vs_nested*100)+T(' pp',' 点')))+
 r.map(v=>mini(defs[v.protocol],v.accuracy/.4,pct(v.accuracy),v.protocol==='nested'||v.protocol==='local_k9'?'var(--accent)':'var(--bad)')).join('')+cap(T('Bars start at zero and end at a scale of 40%. The global variants use held-out information. The two reuse variants choose k on the same rows used to report accuracy.','横条刻度从 0 到 40%。全局处理会接触留出集信息。两个复用版本在用来报分的同一批数据上选择 k。'))),
 panel(heading(T('Isolate the source','把原因拆开看'))+divider+
 '<h3>'+T('1. Keep k fixed at nine','1. 固定 k = 9')+'</h3>'+cap(T('Moving only the supervised screen outside the fold changes the score by ','只将有监督筛选移到折外，得分变化为 ')+signed(100*get('global_screen_k9').vs_local_k9)+T(' percentage points.',' 个百分点。'))+divider+
 '<h3>'+T('2. Keep preprocessing local','2. 预处理都放在折内')+'</h3>'+cap(T('Choosing and reporting k on the same rows changes the score by ','用同一批样本选 k 并汇报分数，相比嵌套验证得分变化为 ')+signed(100*get('local_reuse_k').vs_nested)+T(' points over nested selection.',' 个百分点。'))+
 note(T('For global preprocessing plus reused tuning, the paired 95% simulation interval is ','全局预处理加复用调参的差值，其配对 95% 模拟区间为 ')+jitter(bad.vs_nested_ci_low,bad.vs_nested_ci_high)+T(' percentage points above nested selection.',' 个百分点，参照为完全嵌套。'))+
 cap(T('Intervals reflect 100 independent generated datasets. These differences are not additive.','区间以 100 个独立生成的数据集为单位。这些差值不能直接相加。'))))+
 panel(heading(T('A check on the archived exercise','旧版练习的对照'))+
 '<p>'+T('In the earlier 250 labelled cases, all four fixed-k preprocessing variants gave 94.16%. Moving tuning inside the training folds yielded 93.36%. Screening alone cannot explain that gap. Those historical data are outside this simulation.','旧版 250 个有标签样本中，固定 k 后，四种预处理组合的结果都是 94.16%。在训练折内部重新选 k 后为 93.36%。不能把差距归咎于筛选本身。这些旧样本未用于新模拟。')+'</p>');
}
const scenarioSelect=()=>menu('scenario',T('Generated setting','生成情景'),Object.entries(labels()));
function route(){
 const r=g(state.scenario),c=D.cascade.find(x=>x.scenario===state.scenario);
 const box=(n,label,cls='')=>'<div><b class="'+cls+'">'+fmt(n,0)+'</b><small>'+label+'</small></div>';
 downloadRows=D.cascade;
 return intro(T('04   /   Routing','04   /   上游误差'),T('When the first prediction changes the second','上游分错组，下游排名会变吗？'),T('A group classifier routes each case to one of four threshold rules. Score that same case with the true group and then the predicted group. Only the route changes.','分类器把样本送往四条组内阈值规则之一。对同一个样本分别使用真实组与预测组评估，只有路由发生变化。'))+
 tools(scenarioSelect())+
 layout(panel(heading(T('Rank accuracy','等级准确率'),exportLink())+stats(stat(T('Known group','已知组别'),pct(r.rank_given_clan)),stat(T('Predicted group','预测组别'),pct(r.rank_accuracy)),stat(T('Net gap','净损失'),fmt(c.gap*100)+T(' pp',' 点'),'','bad'))+
 '<h3>'+T('Group classifier accuracy','上游分类器准确率')+'</h3>'+
 mini(T('Majority','多数类'),r.majority_accuracy,pct(r.majority_accuracy),'#7f8c9f')+
 mini(T('Plain kNN','基础 kNN'),r.plain_accuracy,pct(r.plain_accuracy),'#7f8c9f')+
 mini(T('Screened kNN','去冗余 kNN'),r.clan_accuracy,pct(r.clan_accuracy))+
 mini(T('Centroid','质心法'),r.centroid_accuracy,pct(r.centroid_accuracy),'var(--alt)')+
 note(T('A guarded screen skips a second feature if its training correlation with the first is at least 0.95 in magnitude. The rank results above use this screen with kNN.','去冗余筛选会跳过与首列训练相关系数绝对值至少为 0.95 的第二特征。上方的等级结果由去冗余 kNN 路由。'))),
 panel(heading(fmt(c.wrong_route,0)+T(' incorrect routes',' 条错误路由'))+
 '<div class="flow">'+box(c.lost,T('Correct → wrong','由对变错'),'bad')+box(c.rescued,T('Wrong → correct','由错变对'),'good')+box(c.both_correct,T('Both correct','始终正确'))+box(c.both_wrong,T('Both wrong','始终错误'))+'</div>'+
 cap(T('Change in correct predictions divided by 25,600 out-of-fold cases.','用正确数的变化除以全部 25,600 条折外记录。'))+
 '<div class="eq">('+fmt(c.lost,0)+' − '+fmt(c.rescued,0)+') / 25,600<br>= '+pct(c.gap)+'</div>'+
 cap(T('A wrong group can still use a rule that returns the correct rank. The numeric score is fitted separately, so it does not depend on this routing step.','送错组后仍可能碰巧得到正确等级。数值得分另行拟合，不依赖这一步。'))),'equal')+
 panel(heading(T('Threshold recovery and error','阈值恢复与误差'))+table([T('Setting','情景'),T('Correct driver + direction','真变量和方向'),T('Also close cuts','阈值同时接近'),T('Known','已知组'),T('Routed','预测组'),T('Routed tree','树模型')],D.summary.map(a=>[labels()[a.scenario],pct(a.rank_rule_hit),pct(a.rank_cut_hit),pct(a.rank_given_clan),pct(a.rank_accuracy),pct(a.tree_accuracy)]),D.summary.indexOf(r))+
 cap(T('Close cuts require both thresholds within 0.15 predictor units of their generating values. Tree and threshold rules use the same predicted groups.','两条切点与真值的偏差都需不超过 0.15 个原特征单位。树与阈值规则使用相同的预测组。')));
}
function confirm(){
 const rows=D.confirmation.filter(x=>x.scenario===state.source);
 const r=rows.find(x=>x.regime===state.regime);
 downloadRows=D.confirmation;
 const l=D.sensitivity.find(a=>a.law===state.law);
 return intro(T('05   /   Independent simulation seeds','05   /   新随机种子验证'),T('Should we keep several plausible equations?','保留多个候选公式是否更好？'),T('After freezing the first experiment, generate 200 new datasets per setting. Train on 192 rows and evaluate on 64 untouched rows once. Try listing highly correlated substitutes for each selected variable.','冻结第一组结果后，每个情景重新生成 200 份数据。每份使用 192 行训练，在保留的 64 行上评估一次。为每个入选变量列出高度相关的候选项。'))+
 tools(source(),options('regime',T('At evaluation','测试时'),[['ordinary',T('Original dependence','原始关系')],['shifted',T('Break dependence','解除关系')]]))+
 layout(panel(heading(T('Does the list contain the true law?','候选集是否包含真公式？'),exportLink())+
 stats(stat(T('Single match','单式命中'),pct(r.formula_exact,1)),stat(T('Set contains truth','候选集包含真式'),pct(r.formula_in_set,1),'','accent'),stat(T('Mean list size','平均候选数'),fmt(r.mean_formulas,3)))+
 '<h3>'+T('Mean absolute error','平均绝对误差')+'</h3>'+
 mini(T('Single','单式'),r.formula_mae/6,fmt(r.formula_mae,3))+mini(T('List average','候选均值'),r.average_mae/6,fmt(r.average_mae,3),'var(--alt)')+mini(T('Ridge','岭回归'),r.ridge_mae/6,fmt(r.ridge_mae,3),'var(--soft)')+
 cap(T('Scale 0 to 6. The list is constructed from the training set, so changing the test inputs changes MAE but leaves inclusion fixed.','刻度 0 至 6。候选集只取决于训练集。改变测试输入只会影响预测误差，不会改变真式是否在集合内。'))+
 note(T('A list records ambiguity. Averaging its predictions helps with disrupted exact copies but hurts with disrupted near copies.','候选集能显示歧义。副本关系解除后，完全副本情景取平均有利，近似副本情景反而变差。'))),
 panel(heading(T('A separate change to routing','另一个改动，切换路由'))+
 stats(stat('kNN',pct(r.knn_rank_accuracy),T('Rank accuracy','等级准确率')),stat(T('Centroid','质心法'),pct(r.centroid_rank_accuracy),T('Rank accuracy','等级准确率'),'accent'))+
 cap(T('Paired change ','配对变化 ')+signed(r.rank_delta*100)+T(' pp. Approximate 95% interval ',' 点。近似 95% 区间为 ')+jitter(r.rank_ci_low,r.rank_ci_high))+
 note(T('In the reference setting, switching only the route increased held-out rank accuracy from 91.46% to 92.63%. The 1.16-point gain uses unrounded values.','在参照情景中，只改用质心法路由，留出等级准确率从 91.46% 升至 92.63%。以未舍入值计算提高了 1.16 个百分点。'))+
 cap(T('The new seeds test these two ideas under the same synthetic generator. They give no direct evidence on real deployment.','新种子仍采用同一合成机制，结果不能说明真实部署情况。'))))+
 panel(heading(T('When the assumed score law is wrong','假设的得分规律不成立时'))+cap(T('Separate sensitivity analysis on the original four-fold experiment. Smaller MAE is better.','单独的敏感性检验，使用主实验的四折划分。误差越低越好。'))+table([T('True signal','真实信号'),T('Sparse integers','稀疏整数'),T('Continuous refit','连续重拟合'),T('Ridge','岭回归')],D.sensitivity.map((v,i)=>[[T('Integer','整数'),T('Fractional','小数'),T('Dense','稠密')][i],fmt(v.integer_mae,3),fmt(v.refit_mae,3),fmt(v.ridge_mae,3)]),D.sensitivity.indexOf(l)));
}
function page(){return ({recovery,risk,route,confirm,null:negative})[state.page]()}
