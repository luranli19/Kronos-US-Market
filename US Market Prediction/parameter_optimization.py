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
    root.title('Kronos · US Equity Optimization')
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
    ttk.Label(panel,text='Daily forecasts  ·  Dates in MM/DD/YYYY or YYYY-MM-DD',font=('Segoe UI',11,'bold')).grid(row=0,columnspan=2,pady=6)
    field('ticker','Ticker','SPY')
    field('model','Model','Kronos-mini',['Auto',*MODELS])
    field('start','Optimization start',ago(18))
    field('end','Optimization end',ago(6))
    field('test_start','Backtest start',(today-pd.DateOffset(months=6)).strftime('%m/%d/%Y'))
    field('test_end','Backtest end',ago(0))
    windows={'Fixed period':0,'Rolling 3 months':3,'Rolling 6 months':6,'Rolling 12 months':12,'Rolling 36 months':36}
    field('months','Window (monthly steps)','Fixed period',list(windows))
    field('stride','Sample every N sessions','5')
    field('trials','Trials (1–100)','30')
    field('device','Device','auto',['auto','cuda','cpu'])
    offline=tk.BooleanVar(value=False)
    apply=tk.BooleanVar(value=False)
    ttk.Checkbutton(panel,text='Use local data and weights only',variable=offline).grid(row=11,columnspan=2,sticky='w')
    ttk.Checkbutton(panel,text='Apply the best settings even if they underperform the default in backtesting',variable=apply).grid(row=12,columnspan=2,sticky='w')
    status=tk.StringVar(value='Auto splits the trial budget across three models. Use at least 3 trials.')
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
                    messagebox.showerror('Optimization failed',msg,parent=root)
                else:
                    messagebox.showinfo('Optimization complete',msg,parent=root)
                return
        root.after(150,poll)
    def run():
        kw={k:v.get().strip() for k,v in fields.items()}
        kw.update(months=windows[kw['months']],offline=offline.get(),apply=apply.get())
        try:
            for k in ('stride','trials'):
                kw[k]=int(kw[k])
        except ValueError:
            messagebox.showerror('Invalid input','Enter whole numbers for trials and sampling interval.',parent=root)
            return
        button.config(state='disabled')
        status.set('Preparing...')
        threading.Thread(target=worker,args=(kw,),daemon=True).start()
        root.after(150,poll)
    button=ttk.Button(panel,text='Run optimization and backtest',command=run)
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
        parser.add_argument('--apply',action=argparse.BooleanOptionalAction,default=False,
                            help='Activate the best settings for this ticker. Off by default.')
        optimize(**vars(parser.parse_args()))
