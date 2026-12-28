from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from bs4 import BeautifulSoup
from langchain_community.utilities import WikipediaAPIWrapper

import requests
from pprint import pprint
import wikipedia

def web_search(query,max_result=3):
    try:
        search = DuckDuckGoSearchAPIWrapper(
        region="en-us",
        max_results=max_result,
        safesearch="moderate"
        )
    
        results=search.results(query,max_result)
        valid_results=[]
        for result in results:
            url = result.get("link", "")

            if url.startswith(("https://", "http://")):
                valid_results.append(result)

        return valid_results

    except Exception as e:
        print(f"Error occured {e}")
        return []

def web_scrap(url:str):
    try:
        headers = {
        "User-Agent": "MyResearchAgent/1.0 (contact: your-email@example.com)",
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9"
        }
        response=requests.get(url,headers=headers,timeout=10)
        html_text=response.text
        soup = BeautifulSoup(html_text, 'html.parser')
        text_result=soup.get_text(separator=" ", strip=True)
        return (text_result)
    except Exception as e:
        print(f"Failed to scrape {url}: {e}")
        return ""
    


def wikipedia_search(query):

    wiki = WikipediaAPIWrapper(
    lang="en",
    top_k_results=3,
    doc_content_chars_max=2000)
    result=[]
    try:
        documents  = wiki.load(query)
        for doc in documents:
            result.append({
                "url":doc.metadata.get("source"),
                "text_content":doc.page_content
                
            })
        
        return result
    
    except Exception as e:
        print(f"Wikipedia error {e}")
        return []
    
## TEST

#pprint(web_search('What is LLM',2))