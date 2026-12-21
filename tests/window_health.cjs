// 04 §4、07 §5.4。仅测试静态映射与多窗反例，合成数值不进入发布文件。
'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm')
const source=name=>fs.readFileSync(path.resolve(__dirname,'../doc/research/'+name+'.js'),'utf8')
const seeds=[17,29,43],policy={window:5,share:.8,wins:0,findings:0}

function fixture(change=()=>{},mechanism={checks:['A','B'],candidate:'M',label:'例'}){
 const catalog={studies:[]},store={},index={}
 for(let i=0;i<7;i++){
   const key='r'+i,primary='m'+i
   const spec={key,study:'s'+i,version:'1.6',primary,design:'design'+i,audit:'checked',task:'topic'}
   const tags=['E','J','M','A','B'],arms=['joint_E','joint_J',primary,'a','b']
   const design=arms.map((arm,j)=>[arm,tags[j]])
   const plan={design,contrasts:[['M','A'],['M','B'],['M','E'],['M','J']]}
   const configs=Object.fromEntries(arms.map(k=>[k,'cfg-'+k]))
   const rows=arms.flatMap((arm,j)=>seeds.map(seed=>({
     arm,seed,state:'settled',exit_code:0,expected_steps:60,card_hours:1,
     val_auc:[.82,.81,.79,.76,.80][j],val_ap:[.4,.4,.37,.32,.38][j],receipt:key+arm+':'+seed
   })))
   const run={rows,study:spec.study,verified:true,stop:false,queries:0,predictions:0}
   const item={spec,run,capacity:i===6,plan,scope:['sample','dense',[11,12,13]]}
   const identity={group:'a',configs,direction:'one',method:'factorial'}
   if(i===5){run.verified=false;spec.audit=null;rows[0]={arm:'joint_E',seed:17,state:'started'}}
   change(i,item,identity)
   store[key]=item
   catalog.studies.push(spec)
   index[key]=identity
 }
 const args={monitorData:{batches:catalog.studies},windowHealth:index,systemCatalog:catalog,sysItem:k=>store[k],
   sysDataset:k=>k,windowMechanism:()=>mechanism,
   seeds,plans:[],windowOutcome:()=>['end','停止','对照未过'],windowAdvice:()=>({}),
   systemMonitor:{studyWindow:(_,spec)=>store[spec.key].scope},windowPlan:s=>store[s.key].plan,
   windowQuestion:()=>'',branchFamilies:[['one','方向一','',[]],['two','方向二','',[]]]}
 const api=vm.runInNewContext(source('health')+'\n'+source('window-health')+
   '\n;({groups:healthWindowSeries(),api:researchHealth,f:healthFamilies})',args)
 const analysis=api.groups.map(g=>api.api.analyze(g,api.f(g),policy,'all'))
 return {analysis,groups:api.groups}
}

test('多窗用不同的必要配对检查反证，排除在途与容量，保留已结算费用',()=>{
 const {analysis:[s],groups}=fixture()
 assert.equal(groups.length,1)
 assert.equal(s.history.length,6)
 assert.equal(s.lifetime.count,89)
 assert.equal(s.lifetime.cardHours,89)
 assert.equal(s.lifetime.repeated,59)
 assert.equal(s.billed.filter(r=>r.why==='control').length,59)
 assert.equal(s.directions[0].questions,6)
 assert.deepEqual(Array.from(s.risk.signals,x=>x.hit),[true,true,false])
 assert.equal(s.decisions.findings.length,5)
 assert.equal(s.decisions.triggers.length,5)
 assert.equal(s.decisions.responseRate,null)
 assert.equal(s.history.at(-1).scores.auc,null)
 assert.ok(s.history.every(r=>r.scores.treeAuc===null))
})

test('相同周号但数据、协议、工作对照或范围不同时分开统计',()=>{
 const {groups,analysis}=fixture((i,item,meta)=>{
   if(i===0)meta.group='other'
   if(i===1)item.run.rows.forEach(r=>r.expected_steps++)
   if(i===2)meta.configs.joint_J='changed'
   if(i===3)item.spec.version='older'
   if(i===4)item.scope[0]='other'
 })
 assert.equal(groups.length,6)
 assert.ok(analysis.every(s=>s.risk.insufficient&&s.ledger.repeated===0))
})

test('缺对比或未知归属不能当作正常，首结算前不猜训练步数',()=>{
 const {analysis:[s]}=fixture((i,item,meta)=>{
   if(i===0)item.plan.contrasts.splice(1,1)
   if(i===1)meta.direction=null
   if(i===5)item.run.rows.forEach(r=>r.state='started')
 })
 assert.equal(s.history.length,5)
 assert.deepEqual(Array.from(s.risk.signals,x=>x.hit),[null,true,null])
 assert.equal(s.decisions.yieldRate,null)
 assert.equal(s.risk.level,null)
 assert.ok(s.directions.some(g=>g.key==='unclassified'&&g.cardHours===15))
})

test('非主候选的必要比较计入结论和停止条件，缺配对就不判断',()=>{
 const {analysis:[s]}=fixture((i,item)=>{
   if(i!==1)item.plan.contrasts.push(['B','A'])
   // 主候选胜过 A，但真正要验证的第二组 B 低于 A。
   item.run.rows.filter(r=>r.arm==='b').forEach(r=>{r.val_auc=.55;r.val_ap=.2})
 },{checks:['A'],otherPair:['B','A'],candidate:'M',label:'例'})
 assert.equal(s.decisions.triggers.length,4)
 assert.equal(s.decisions.findings.length,1)
 assert.deepEqual(Array.from(s.history[0].note.test[1]),['b','a'])
 assert.equal(s.history[1].note.test.length,0)
})

test('没有对应核验摘要的批次不能补零或计入模型胜负',()=>{
 const {analysis:[s]}=fixture((i,item)=>{
   if(i===2)item.spec.audit=null
 })
 assert.equal(s.history[2].scores.auc,null)
 assert.equal(s.history[2].win,null)
 assert.equal(s.history[2].conclusion.status,'unknown')
 assert.equal(s.risk.signals[1].hit,null)
 assert.equal(s.risk.signals[2].hit,null)
 assert.equal(s.ledger.count,89)
})
