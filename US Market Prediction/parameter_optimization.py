"""Interactive parameter optimization. With arguments this runs as a CLI."""
import argparse
import sys
import queue
import threading
import traceback
from kronos_optimization.ticker import optimize, MODELS


def gui():
    import tkinter as tk
    from tkinter import ttk, messagebox
    import pandas as pd

    root=tk.Tk()
    root.title('Kronos · 美股参数优化')
    panel=ttk.Frame(root,padding=18)
    panel.grid(sticky='nsew')
    panel.columnconfigure(1,weight=1)
    today=pd.Timestamp.now(tz='America/New_York').tz_localize(None).normalize()
    def ago(months):
        return (today-pd.DateOffset(months=months)-pd.Timedelta(days=1)).strftime('%m/%d/%Y')
    fields={}
    def field(key,label,value,options=None):
        row=len(fields)+1
        ttk.Label(panel,text=label).grid(row=row,column=0,sticky='w',pady=4,padx=6)
        v=tk.StringVar(value=value)
        fields[key]=v
        widget=(ttk.Combobox(panel,textvariable=v,values=options,state='readonly')
                if options else ttk.Entry(panel,textvariable=v))
        widget.grid(row=row,column=1,sticky='ew',pady=3)
    ttk.Label(panel,text='日线预测  /  日期格式 MM/DD/YYYY 或 YYYY-MM-DD',font=('Microsoft YaHei',11,'bold')).grid(row=0,columnspan=2,pady=6)
    field('ticker','股票代码','SPY')
    field('model','模型','Kronos-mini',['Auto',*MODELS])
    field('start','优化开始',ago(18))
    field('end','优化结束',ago(6))
    field('test_start','独立回测开始',(today-pd.DateOffset(months=6)).strftime('%m/%d/%Y'))
    field('test_end','独立回测结束',ago(0))
    windows={'固定区间':0,'滚动 3 个月':3,'滚动 6 个月':6,'滚动 12 个月':12,'滚动 36 个月':36}
    field('months','优化窗口（每月移动）','固定区间',list(windows))
    field('stride','每隔几个交易日取样','5')
    field('trials','优化次数（1–100）','30')
    field('device','计算设备','auto',['auto','cuda','cpu'])
    offline=tk.BooleanVar(value=False)
    apply=tk.BooleanVar(value=True)
    ttk.Checkbutton(panel,text='离线使用本地行情和权重',variable=offline).grid(row=11,columnspan=2,sticky='w')
    ttk.Checkbutton(panel,text='完成后自动启用该股票的优化参数（即使回测弱于默认值）',variable=apply).grid(row=12,columnspan=2,sticky='w')
    status=tk.StringVar(value='Auto 模式在三个模型间分配总次数，至少需要 3 次。')
    ttk.Label(panel,textvariable=status,wraplength=450).grid(row=13,columnspan=2,sticky='w',pady=8)
    messages=queue.Queue()
    def worker(kwargs):
        try:
            out,summary=optimize(**kwargs,notify=lambda msg: messages.put(('progress',msg)))
            messages.put(('done',summary))
        except Exception as exc:
            traceback.print_exc()
            messages.put(('error',str(exc)))
    def poll():
        while not messages.empty():
            kind,msg=messages.get()
            status.set(msg)
            if kind!='progress':
                button.config(state='normal')
                if kind=='error':
                    messagebox.showerror('未完成',msg,parent=root)
                else:
                    messagebox.showinfo('优化完成',msg,parent=root)
                return
        root.after(150,poll)
    def run():
        kw={k:v.get().strip() for k,v in fields.items()}
        kw.update(months=windows[kw['months']],offline=offline.get(),apply=apply.get())
        try:
            for k in ('stride','trials'):
                kw[k]=int(kw[k])
        except ValueError:
            messagebox.showerror('输入错误','优化次数和取样间隔必须是整数。',parent=root)
            return
        button.config(state='disabled')
        status.set('准备中…')
        threading.Thread(target=worker,args=(kw,),daemon=True).start()
        root.after(150,poll)
    button=ttk.Button(panel,text='开始优化与独立回测',command=run)
    button.grid(row=14,columnspan=2,sticky='ew')
    root.mainloop()


if __name__=='__main__':
    if len(sys.argv)==1:
        gui()
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        for flag in ('ticker','start','end','test-start','test-end'):
            parser.add_argument('--'+flag,required=True)
        parser.add_argument('--model',choices=['Auto',*MODELS],default='Kronos-mini')
        parser.add_argument('--months',type=int,choices=[0,3,6,12,36],default=0)
        parser.add_argument('--stride',type=int,default=5)
        parser.add_argument('--trials',type=int,default=30)
        parser.add_argument('--device',default='auto',choices=['auto','cuda','cpu'])
        parser.add_argument('--offline',action='store_true')
        parser.add_argument('--no-apply',dest='apply',action='store_false')
        optimize(**vars(parser.parse_args()))
