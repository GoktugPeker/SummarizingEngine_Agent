import dotenv
from langgraph.graph import StateGraph,START,END
from langchain_core.prompts import SystemMessagePromptTemplate,AIMessagePromptTemplate,HumanMessagePromptTemplate,ChatPromptTemplate,PromptTemplate
from typing import TypedDict,List,Dict,Optional,Union,Annotated
import operator
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from utils import web_search,web_scrap,wikipedia_search
import os
from pprint import pprint
import wikipedia
from pydantic import BaseModel,Field

load_dotenv()

API_KEY=os.getenv("OPENAI_API_KEY")
llm=ChatOpenAI(model="gpt-4o-mini",api_key=API_KEY)

class ResearchState(TypedDict):
    """A state in the research graph."""
    question: str
    search_query: List[str]
    summaries: Annotated[List[Dict[str, Union[str, float]]], operator.add]
    research_report:str

    
class RelavancyScore(BaseModel):
        relevancy: float = Field(
        ge=0.0,
        le=1.0,
        description="Relevancy score between 0 and 1"
        )
    



def query_generator(state:ResearchState):
    """Generate 3 queries related to user question"""
    number_of_queries=3
    system_prompt_template="""You are an analyzer that reads the user question and generates search queries for further web searches.
Each query must be relevant and preserve the core meaning of the original question.
Return exactly {number_of_queries} queries, one per line, with no numbering.

user question: {question}
"""
    system_prompt=system_prompt_template.format(
        question=state['question'],
        number_of_queries=number_of_queries,
    )

    response=llm.invoke(system_prompt)
    queries=[q.strip() for q in response.content.split("\n") if q.strip()]
    return {"search_query":queries}


wikipedia.set_lang("en")       

def web_search_node(state:ResearchState):
    """Analyze the result of the web search & Scrap and rank based on relavancy treshold"""
    
    relavancy_score_system_prompt_template=""" You are an analyzer of scraped webpage content.

    Evaluate how relevant the webpage content is to the query.

    Assign a relevancy score between 0.0 and 1.0.

    0.0 = Completely irrelevant
    0.5 = Partially relevant
    1.0 = Highly relevant

    Query: {query}

    Webpage content: {text_content}"""
    
    queries=state["search_query"]
    # relavancy_treshold=0.70
    text_dict=[]
    
    llm_relavancy=llm.with_structured_output(RelavancyScore)

    
    for q in queries:
        urls=web_search(q)
        for url in [u['link'] for u in urls]:
            text_content=web_scrap(url)
            if not text_content:
                continue
            
            error_messages = [
            "temporarily unavailable",
            "security check required",
            "there was a problem providing the content",
            "please set a user-agent",
            "enable javascript and cookies"
            ]

            if any(error in text_content.lower() for error in error_messages):
                continue
            
            
            relavancy_score_system_prompt=relavancy_score_system_prompt_template.format(query=q,text_content=text_content)
            
            relavancy_score=llm_relavancy.invoke(relavancy_score_system_prompt).relevancy
            text_dict.append({
                'query': q,
                'url': url,
                'text_content': text_content,
                'relavancy_score': relavancy_score
                })

    ## Selecting Top 5 text content for summarazation
    
    top_5_content=sorted(text_dict,key=lambda x:x['relavancy_score'],reverse=True)[:5]  
    
    return {"summaries":top_5_content}         
            


def wikipedia_search_node(state:ResearchState):
    """Wikipedia search for user query"""
    
    queries=state["search_query"]
    text_dict=[]
    
    llm_relavancy=llm.with_structured_output(RelavancyScore)
    
    wikipedia_search_relavancy_system_prompt_template=""" You are an analyzer of wikipedia content.

    Evaluate how relevant the  content is to the query.

    Assign a relevancy score between 0.0 and 1.0.

    0.0 = Completely irrelevant
    0.5 = Partially relevant
    1.0 = Highly relevant

    Query: {query}

    Wikipedia content: {text_content}"""
    

    for q in queries:
        results=wikipedia_search(q)
        for r in results:
            wikipedia_search_relavancy_system_prompt=wikipedia_search_relavancy_system_prompt_template.format(query=q,text_content=r['text_content'])
            relavancy_score=llm_relavancy.invoke(wikipedia_search_relavancy_system_prompt).relevancy
            if relavancy_score<0.70:
                continue
            if relavancy_score>=0.70:
                text_dict.append({
                'query': q,
                'url': r['url'],
                'text_content': r['text_content'],
                'relavancy_score': relavancy_score
                })
    # return text_dict            
    return {"summaries":text_dict}
            
        
def summarizer(state:ResearchState):
    """summarize the web and wikipedia results"""
    original_question=state['question']
    summary=state["summaries"]
    text_content=[s['text_content'] for s in summary] 
    queries=state['search_query']
    
    research_report_prompt_template="""
    
    You are a professional researcher that generates research reports using the resources provided.
    
    Analyze and generate a research report using {summary} of the texts or docs downloaded or scrabed from different networks.
    
    Research Report must be aligned with original user question and ans must be relative to related queries.
    
    User Original Question:{original_question} 
    Queries:{queries}
    
    """
    research_report_prompt=research_report_prompt_template.format(summary=text_content,original_question=original_question,queries=queries)
    response=llm.invoke(research_report_prompt)
    
    return {"research_report":response}
       
       
### COMPILING & GRAPH ARCHITECTURE


graph=StateGraph(ResearchState)
graph.add_node("query_generator",query_generator)
graph.add_node("web_search_node",web_search_node)       
graph.add_node("wikipedia_search_node",wikipedia_search_node)       
graph.add_node("summarizer",summarizer)

graph. add_edge(START,"query_generator")  
     
graph. add_edge("query_generator","web_search_node")       
graph. add_edge("query_generator","wikipedia_search_node")
       
graph.add_edge(
    ["web_search_node", "wikipedia_search_node"],
    "summarizer"
)     

graph. add_edge("summarizer",END)  

app=graph.compile()     
       
              
            
 
if __name__ == "__main__":
    # pprint(query_generator({"question": "What is LLM"}))      
    # pprint(web_search({'search_query': ['What does LLM stand for?',
                #   'What is the meaning of LLM in different contexts?',
                #   'Applications and uses of LLM in technology and education.']}))
    
    # pprint(wikipedia_search_node({'search_query': ['What does LLM stand for?',
    #               'What is the meaning of LLM in different contexts?',
    #               'Applications and uses of LLM in technology and education.']}))    
    
    result = app.invoke({
    "question": input("Ask Question: ")
})
    pprint(result['research_report'].content)
    
    



    
    
    
    
    
