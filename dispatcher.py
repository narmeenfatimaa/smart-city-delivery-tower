"""Person 2 — guarded LLM dispatcher with offline fallback and failure audit."""
from __future__ import annotations
import json, os, re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from config import get_stamp

TOOL_SCHEMAS = {
    "plan_route": {"required":{"start":list,"goals":list},"optional":{"risk_aware":bool}},
    "simulate": {"required":{"days":int},"optional":{"configuration":str}},
    "reschedule": {"required":{"disruption":dict},"optional":{"parcels":list}},
    "query_risk": {"required":{"location":str},"optional":{"conditions":dict}},
}
VALID_CONFIGS={"C0","C1","C2"}
VALID_DISRUPTIONS={"vehicle_breakdown","depot_outage","rival_swarm","road_closure","rush_parcel"}

class ArgumentValidationError(ValueError): pass

def validate_tool_call(name: str, args: dict) -> dict:
    if name not in TOOL_SCHEMAS: raise ArgumentValidationError(f"Unknown tool: {name}")
    if not isinstance(args,dict): raise ArgumentValidationError("Tool arguments must be an object")
    schema=TOOL_SCHEMAS[name]
    missing=set(schema['required'])-set(args)
    extra=set(args)-set(schema['required'])-set(schema['optional'])
    if missing: raise ArgumentValidationError(f"Missing required arguments: {sorted(missing)}")
    if extra: raise ArgumentValidationError(f"Unexpected arguments: {sorted(extra)}")
    for key,typ in {**schema['required'],**schema['optional']}.items():
        if key in args and (not isinstance(args[key],typ) or (typ is int and isinstance(args[key],bool))):
            raise ArgumentValidationError(f"{key} must be {typ.__name__}")
    if name=="plan_route":
        for key in ("start","goals"):
            vals=args[key] if key=="goals" else [args[key]]
            if key=="goals" and not vals: raise ArgumentValidationError("goals cannot be empty")
            for pos in vals:
                if not isinstance(pos,(list,tuple)) or len(pos)!=2 or any(type(x) is not int or not 0<=x<33 for x in pos):
                    raise ArgumentValidationError(f"{key} contains an invalid 33x33 grid coordinate")
    elif name=="simulate":
        if not 1<=args['days']<=30: raise ArgumentValidationError("days must be between 1 and 30")
        if args.get('configuration','C1') not in VALID_CONFIGS: raise ArgumentValidationError("configuration must be C0, C1 or C2")
    elif name=="reschedule":
        d=args['disruption']
        if set(d)-{'type','target','slot'}: raise ArgumentValidationError("disruption has unknown fields")
        if d.get('type') not in VALID_DISRUPTIONS: raise ArgumentValidationError("invalid disruption type")
        if type(d.get('slot')) is not int or not 0<=d['slot']<12: raise ArgumentValidationError("disruption.slot must be in 0..11")
        if type(d.get('target')) is not int or d['target']<0: raise ArgumentValidationError("disruption.target must be a non-negative integer")
        if d['type']=='vehicle_breakdown' and d['target'] not in (0,1,2): raise ArgumentValidationError("vehicle target must be 0, 1 or 2")
        if d['type']=='depot_outage' and d['target'] not in (1,2): raise ArgumentValidationError("depot outage target must be 1 or 2")
    elif name=="query_risk":
        allowed={"north","south","east","west","east corridor","north corridor","south corridor","west corridor","all"}
        if args['location'].strip().lower() not in allowed: raise ArgumentValidationError("location is not a known city region")
    return args

def _standalone_tool_stubs():
    """Safe placeholders; replace with Person 1 adapters during integration."""
    return {
        "plan_route": lambda **kw: {"status":"stub", "message":"Connect oel_bridge.plan(start, goals, cost_override=None).", "request":kw},
        "simulate": lambda **kw: {"status":"stub", "message":"Connect simulator.run_day_simulation(...).", "request":kw},
        "reschedule": lambda **kw: {"status":"stub", "message":"Connect generate_schedule(...) and simulator disruption handler.", "request":kw},
        "query_risk": lambda **kw: {"status":"stub", "message":"Connect risk.get_risk(...).", "request":kw},
    }

def openai_json_router(request: str, tool_names):
    """Optional OpenAI-compatible JSON router. Requires OPENAI_API_KEY + openai package."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the optional openai package to use live LLM routing") from exc
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not configured")
    client=OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    prompt=(
        f"Select exactly one tool from: {', '.join(tool_names)}. "
        "Return JSON only with keys tool and arguments. Never invent coordinates, "
        "slots, vehicle IDs, disruption types, or city regions. If ambiguous, "
        "choose query_risk with location all. Request: " + request
    )
    response=client.chat.completions.create(model=os.environ.get("OPENAI_MODEL","gpt-4o-mini"),
        response_format={"type":"json_object"},messages=[{"role":"user","content":prompt}],temperature=0)
    return json.loads(response.choices[0].message.content)

class Dispatcher:
    def __init__(self, tools: Optional[Dict[str,Callable]]=None, *, llm_client=None,
                 log_path="outputs/dispatcher_logs/failures.jsonl"):
        self.tools=tools if tools is not None else _standalone_tool_stubs()
        self.llm_client=llm_client; self.log_path=Path(log_path)
        self.log_path.parent.mkdir(parents=True,exist_ok=True)

    def _log_failure(self, request, proposed, reason):
        record={"timestamp":datetime.now(timezone.utc).isoformat(),"request":request,
                "proposed":proposed,"reason":str(reason),"stamp":get_stamp()}
        with self.log_path.open('a',encoding='utf-8') as f: f.write(json.dumps(record)+"\n")

    def _rule_route(self, text):
        q=text.lower()
        if any(w in q for w in ("risk","risky","danger","delay probability")):
            return "query_risk",{"location":"east corridor" if "east" in q else "north corridor" if "north" in q else "south corridor" if "south" in q else "west corridor" if "west" in q else "all"}
        if any(w in q for w in ("breaks down","breakdown","outage","disruption","reschedule","swarm")):
            typ="vehicle_breakdown" if any(w in q for w in ("breaks down","breakdown")) else "depot_outage" if "outage" in q else "rival_swarm" if "swarm" in q else "road_closure"
            m=re.search(r"vehicle\s+(\d+)",q); target=int(m.group(1))-1 if m else (2 if typ=="vehicle_breakdown" else 1 if typ=="depot_outage" else 3)
            sm=re.search(r"slot\s+(\d+)",q); slot=int(sm.group(1)) if sm else 3
            return "reschedule",{"disruption":{"type":typ,"target":max(0,target),"slot":slot}}
        if any(w in q for w in ("simulate","simulation","run the day","run for","compare","days")):
            m=re.search(r"(\d+)\s+days?",q); days=int(m.group(1)) if m else 1
            cfg="C2" if "risk" in q else "C1"
            return "simulate",{"days":days,"configuration":cfg}
        m=re.search(r"stop\s+(\d+)",q)
        if m:
            # OEL delivery-stop index is 1-based in natural language.
            stop=int(m.group(1))-1
            coords=[(6,6),(28,3),(25,5),(7,30),(29,25)]
            if 0<=stop<len(coords): return "plan_route",{"start":[32,19],"goals":[list(coords[stop])]}
        return "query_risk",{"location":"all"}

    def _llm_route(self, request):
        if self.llm_client is None: return self._rule_route(request)
        # OpenAI-compatible client; model must return JSON {tool, arguments}.
        response=self.llm_client(request, list(TOOL_SCHEMAS.keys()))
        if not isinstance(response,dict) or set(response)!={"tool","arguments"}:
            raise ArgumentValidationError("LLM response must contain exactly tool and arguments")
        return response['tool'],response['arguments']

    def dispatch(self, request: str, expected_tool: Optional[str] = None):
        proposed=None
        try:
            name,args=self._llm_route(request); proposed={"tool":name,"arguments":args}
            if expected_tool and name != expected_tool:
                raise ArgumentValidationError(f"Wrong tool selected: expected {expected_tool}, got {name}")
            args=validate_tool_call(name,args)
            if name not in self.tools:
                return {"ok":True,"tool":name,"arguments":args,"result":{"status":"validated_only","message":"No live adapter connected; tool call validated but not executed."},"stamp":get_stamp()}
            result=self.tools[name](**args)
            return {"ok":True,"tool":name,"arguments":args,"result":result,"stamp":get_stamp()}
        except Exception as exc:
            self._log_failure(request,proposed,str(exc))
            return {"ok":False,"tool":proposed.get('tool') if proposed else None,
                    "error":str(exc),"stamp":get_stamp()}

TEST_CASES=[
 ("Deliver stop 3 first.","plan_route"),
 ("Is the east corridor risky now?","query_risk"),
 ("Reschedule after vehicle 2 breaks down.","reschedule"),
 ("Run a one-day simulation using C1.","simulate"),
 ("Plan a route from the depot to stop 5.","plan_route"),
 ("Is the north corridor likely to experience delays?","query_risk"),
 ("The depot has an outage; reschedule from slot 4.","reschedule"),
 ("Compare the three configurations over 10 days.","simulate"),
 ("A rival swarm disrupts operations; reschedule at slot 6.","reschedule"),
 ("What is the risk in the south corridor?","query_risk"),
]

def run_dispatcher_tests(dispatcher=None, output_path="outputs/dispatcher_logs/test_results.json"):
    d=dispatcher or Dispatcher(); rows=[]
    for request, expected in TEST_CASES:
        result=d.dispatch(request, expected_tool=expected)
        rows.append({"request":request,"expected_tool":expected,"ok":result['ok'],"tool":result.get('tool'),
                     "error":result.get('error'),"result":result.get('result')})
    payload={"stamp":get_stamp(),"tests":rows,"passed":sum(x['ok'] for x in rows),"total":len(rows)}
    path=Path(output_path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(get_stamp()); print(f"Dispatcher harness: {payload['passed']}/{payload['total']} requests safely routed/validated")
    return payload

if __name__=='__main__': run_dispatcher_tests()
