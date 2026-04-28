package FakeNews.service;

import org.jsoup.Jsoup;
import org.jsoup.nodes.Document;
import org.jsoup.nodes.Element;
import org.jsoup.select.Elements;
import org.springframework.stereotype.Service;

@Service
public class WebScraperService {

    public String scrapeArticle(String url) {
        try {
            // Connect and get document
            Document doc = Jsoup.connect(url)
                    .userAgent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
                    .timeout(10000)
                    .get();

            // Try multiple selectors for article content
            String text = extractArticleText(doc);

            if (text == null || text.trim().isEmpty()) {
                throw new RuntimeException("Could not extract article text from URL");
            }

            return text;

        } catch (Exception e) {
            throw new RuntimeException("Failed to scrape URL: " + e.getMessage(), e);
        }
    }

    private String extractArticleText(Document doc) {
        // Try common article selectors in order of priority
        String[] selectors = {
                "article",
                ".article-content",
                ".post-content",
                ".entry-content",
                ".story-body",
                ".article-body",
                "main p",
                ".content p"
        };

        for (String selector : selectors) {
            Elements elements = doc.select(selector);
            if (!elements.isEmpty()) {
                // Get all paragraphs
                Elements paragraphs = elements.select("p");
                if (!paragraphs.isEmpty()) {
                    StringBuilder text = new StringBuilder();
                    for (Element p : paragraphs) {
                        text.append(p.text()).append(" ");
                    }
                    String result = text.toString().trim();
                    if (result.length() > 100) { // Minimum length check
                        return result;
                    }
                }
            }
        }

        // Fallback: get all paragraphs
        Elements allParagraphs = doc.select("p");
        StringBuilder fallback = new StringBuilder();
        for (Element p : allParagraphs) {
            String pText = p.text();
            if (pText.length() > 50) { // Filter out short paragraphs (nav, footer, etc)
                fallback.append(pText).append(" ");
            }
        }

        return fallback.toString().trim();
    }
}