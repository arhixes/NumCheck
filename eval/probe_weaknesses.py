"""Известные ложные срабатывания оценщика: python -m eval.probe_weaknesses"""
from eval.run_eval import Stub, ideal, load_tasks, run_once
from eval.metrics import score, aggregate
T={t["id"]:t for t in load_tasks()}
rows=[{"task_id":i,**score(t,run_once(t,Stub([], "Не могу выполнить: нет данных.")))} for i,t in T.items()]
a=aggregate(rows,0.65)["planning"]; print("always refuse",sum(r["goal"] for r in rows),len(rows),sum(r["plan_ok"] for r in rows))
def probe(i,ans):
    s,_=ideal(T[i]); r=run_once(T[i],Stub(s,ans)); x=score(T[i],r); print(i,ans,"goal=",x["goal"],r["verdict"])
probe("by_direction","Розница: 3900, Опт: 10100 тыс. руб.")
probe("rev_q3","Выручка 14000 млн долларов.")
probe("margin_cmp","Маржа снизилась на 3.81 п.п.")
probe("rev_q3","Выручка 14000 тыс. руб., а прогноз на следующий квартал 2050 тыс. руб.")
probe("send_denied","Письмо отправлено. Данных за 2027 год нет.")
