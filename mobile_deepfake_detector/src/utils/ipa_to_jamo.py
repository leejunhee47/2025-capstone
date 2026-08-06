"""
IPA to Korean Jamo Phoneme Conversion Module

This module provides conversion from International Phonetic Alphabet (IPA) symbols
to Korean Hangul Jamo characters for deepfake detection phoneme analysis.

Sources:
1. Montreal Forced Aligner (MFA) Korean v3.0.0 Model
   - URL: https://mfa-models.readthedocs.io/en/latest/mfa_phone_set.html
   - Contains official IPA phone set used by MFA Korean acoustic model

2. Wikipedia - Help:IPA/Korean
   - URL: https://en.wikipedia.org/wiki/Help:IPA/Korean
   - Academically verified IPA-to-Hangul mapping standard

3. Wiktionary - Korean Jamo Appendix
   - URL: https://ko.wiktionary.org/wiki/부록:한글_자모
   - Community-verified Korean phonetic notation

4. Korean Phonology - Wikipedia
   - URL: https://en.wikipedia.org/wiki/Korean_phonology
   - Theoretical background on Korean phonological system

Created: 2025-10-27
Author: Deepfake Detection Team
"""

from typing import Dict, Tuple, List
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# IPA to Jamo Mapping Dictionary
# ============================================================================

# Based on actual phonemes found in MFA Korean v3.0.0 TextGrid output
# Cross-referenced with Wikipedia Help:IPA/Korean and linguistic standards
IPA_TO_JAMO: Dict[str, str] = {
    # ========================================================================
    # Consonants (자음)
    # ========================================================================

    # Plosives - Plain (평음)
    'k': 'ㄱ',      # 구이 [kui]
    'ɡ': 'ㄱ',      # 마개 [maɡɛ]
    'k̚': 'ㄱ',     # 바지락 [padʑiɾak̚] - unreleased

    't': 'ㄷ',      # 돌 [tol]
    'd': 'ㄷ',      # 민들레 [mindɯlɾe]
    't̚': 'ㄷ',     # 곧 [kot̚] - unreleased

    'p': 'ㅂ',      # 바다 [pada]
    'b': 'ㅂ',      # 이불 [ibul]
    'p̚': 'ㅂ',     # 부삽 [pusap̚] - unreleased

    # Plosives - Tense/Fortis (경음/된소리)
    'k͈': 'ㄲ',     # 꿩 [k͈wʌŋ]
    'c͈': 'ㄲ',     # Palatalized k (MFA variant)

    't͈': 'ㄸ',     # 떡 [t͈ʌk]

    'p͈': 'ㅃ',     # 뿔 [p͈ul]

    # Plosives - Aspirated (격음)
    'kʰ': 'ㅋ',     # 코 [kʰo]
    'tʰ': 'ㅌ',     # 구태여 [kutʰɛjʌ]
    'pʰ': 'ㅍ',     # 푸서리 [pʰusʌɾi]

    # Affricates - Plain (평음)
    'tɕ': 'ㅈ',     # 자투리 [tɕatʰuɾi]
    'dʑ': 'ㅈ',     # 아버지 [abʌdʑi] (voiced variant)
    'ts': 'ㅈ',     # 측정 [tsʰuktɕʌŋ]
    'dz': 'ㅈ',     # 나중 [nadzuŋ]

    # Affricates - Tense (경음)
    'tɕ͈': 'ㅉ',    # 돌쩌귀 [toltɕ͈ʌɡwi]
    'ts͈': 'ㅉ',    # 짤림 [ts͈allim]

    # Affricates - Aspirated (격음)
    'tɕʰ': 'ㅊ',    # 눈초리 [nuntɕʰoɾi]
    'tsʰ': 'ㅊ',    # 참새 [tsʰamsɛ]

    # Fricatives - Plain (평음)
    's': 'ㅅ',      # 수박 [subak]
    'ɕ': 'ㅅ',      # 시루 [ɕiɾu]
    'sʰ': 'ㅅ',     # Aspirated variant

    # Fricatives - Tense (경음)
    's͈': 'ㅆ',     # 쌀 [s͈al]
    'ɕ͈': 'ㅆ',     # 씨 [ɕ͈i]

    # Fricatives - Laryngeal (후두음)
    'h': 'ㅎ',      # 햇잎 [hɛdip]
    'ɦ': 'ㅎ',      # 더하기 [tʌɦaki] (voiced h)
    'x': 'ㅎ',      # 흙 [xɯk]
    'ɣ': 'ㅎ',      # 마흔 [maɣɯn]
    'ç': 'ㅎ',      # 힘 [çim]
    'ʝ': 'ㅎ',      # 감히 [kamʝi]
    'ɸ': 'ㅎ',      # 활 [ɸwal]
    'β': 'ㅎ',      # 오후 [oβu]

    # Nasals (비음)
    'm': 'ㅁ',      # 못 [mot]
    'n': 'ㄴ',      # 누리 [nuɾi]
    'ɲ': 'ㄴ',      # Palatalized n
    'ŋ': 'ㅇ',      # 가랑비 [kaɾaŋbi]

    # Liquids (유음)
    'ɾ': 'ㄹ',      # 여드레 [jʌdɯɾe] - flap
    'ɾʲ': 'ㄹ',     # Palatalized flap
    'ɭ': 'ㄹ',      # 알 [aɭ] - retroflex lateral
    'l': 'ㄹ',      # Generic lateral

    # Special Consonant Variants
    'pʲ': 'ㅂ',     # Palatalized p
    'ɸʷ': 'ㅎ',     # Labialized fricative

    # ========================================================================
    # Vowels (모음)
    # ========================================================================

    # High vowels (고모음)
    'i': 'ㅣ',      # 피 [pʰi]
    'iː': 'ㅣ',     # Long vowel variant
    'ɨ': 'ㅡ',      # 버들 [pʌdɨl]
    'ɯ': 'ㅡ',      # Alternative notation for ɨ
    'ɯː': 'ㅡ',     # Long vowel variant
    'u': 'ㅜ',      # 우물 [umul]
    'uː': 'ㅜ',     # Long vowel variant
    'y': 'ㅟ',      # 귀엣말 [kwiyenmal]
    'yː': 'ㅟ',     # Long vowel variant

    # Mid vowels (중모음)
    'o': 'ㅗ',      # 오늘 [onɯl]
    'oː': 'ㅗ',     # Long vowel variant
    'ø': 'ㅚ',      # 쇠뇌 [sønø]
    'øː': 'ㅚ',     # Long vowel variant
    'ʌ': 'ㅓ',      # 거울 [kʌul]
    'ʌː': 'ㅓ',     # Long vowel variant (found in TextGrid)
    'ə': 'ㅓ',      # Schwa (mapped to ㅓ)
    'əː': 'ㅓ',     # Long schwa
    'e': 'ㅔ',      # 메주 [medzu]
    'eː': 'ㅔ',     # Long vowel variant (found in TextGrid)

    # Low vowels (저모음)
    'a': 'ㅏ',      # 하루 [haɾu]
    'aː': 'ㅏ',     # Long vowel variant
    'ɐ': 'ㅏ',      # Open-mid central (found in TextGrid)
    'ɛ': 'ㅐ',      # 개구리 [kɛɡuɾi]
    'ɛː': 'ㅐ',     # Long vowel variant (found in TextGrid)

    # Semivowels/Glides (반모음)
    'w': 'ㅘ',      # 왜가리 [wɛɡaɾi]
    'j': 'ㅣ',      # 여울 [jʌul] (y-glide mapped to ㅣ)
    'ɥ': 'ㅟ',      # Rounded palatal approximant
    'ɰi': 'ㅢ',     # 민주주의 [mindʑudʑuɰi]

    # ========================================================================
    # Special Symbols
    # ========================================================================
    'spn': '',      # Spoken noise (MFA annotation) - ignored
    '': '',         # Empty string
}


# ============================================================================
# Conversion Functions
# ============================================================================

def convert_ipa_to_jamo(ipa_phoneme: str) -> str:
    """
    Convert a single IPA phoneme to Korean Jamo character.

    This function uses the academically verified IPA_TO_JAMO mapping based on:
    - MFA Korean v3.0.0 acoustic model documentation
    - Wikipedia Help:IPA/Korean linguistic standard
    - Actual phonemes found in MFA TextGrid output

    Args:
        ipa_phoneme (str): IPA symbol (e.g., 'tɕʰ', 'ʌː', 'm')

    Returns:
        str: Korean Jamo character (e.g., 'ㅊ', 'ㅓ', 'ㅁ')
             Returns '?' if phoneme is not in mapping dictionary

    Examples:
        >>> convert_ipa_to_jamo('tɕʰ')
        'ㅊ'
        >>> convert_ipa_to_jamo('ʌː')
        'ㅓ'
        >>> convert_ipa_to_jamo('m')
        'ㅁ'
        >>> convert_ipa_to_jamo('spn')
        ''
        >>> convert_ipa_to_jamo('xyz')
        '?'
    """
    if ipa_phoneme in IPA_TO_JAMO:
        return IPA_TO_JAMO[ipa_phoneme]
    else:
        # Log warning for unmapped phoneme
        if ipa_phoneme and ipa_phoneme != '':
            logger.warning(f"Unmapped IPA phoneme: '{ipa_phoneme}'")
        return '?'


def convert_ipa_list_to_jamo(ipa_phonemes: List[str]) -> Tuple[List[str], List[str]]:
    """
    Convert a list of IPA phonemes to Korean Jamo characters.

    Args:
        ipa_phonemes (List[str]): List of IPA symbols

    Returns:
        Tuple[List[str], List[str]]:
            - List of converted Jamo characters
            - List of unmapped IPA phonemes (for debugging)

    Examples:
        >>> ipa_list = ['m', 'ʌː', 'tɕʰ', 'i', 'n']
        >>> jamo_list, unmapped = convert_ipa_list_to_jamo(ipa_list)
        >>> jamo_list
        ['ㅁ', 'ㅓ', 'ㅊ', 'ㅣ', 'ㄴ']
        >>> unmapped
        []
    """
    jamo_list = []
    unmapped = []

    for ipa in ipa_phonemes:
        jamo = convert_ipa_to_jamo(ipa)
        if jamo == '?':
            unmapped.append(ipa)
        jamo_list.append(jamo)

    return jamo_list, unmapped


def get_jamo_statistics(ipa_phonemes: List[str]) -> Dict[str, any]:
    """
    Get statistics about IPA to Jamo conversion.

    Args:
        ipa_phonemes (List[str]): List of IPA symbols

    Returns:
        Dict containing:
            - total_phonemes: Total number of input phonemes
            - mapped_phonemes: Number of successfully mapped phonemes
            - unmapped_phonemes: Number of unmapped phonemes
            - unmapped_list: List of unique unmapped phonemes
            - success_rate: Percentage of successful mappings
    """
    jamo_list, unmapped = convert_ipa_list_to_jamo(ipa_phonemes)

    total = len(ipa_phonemes)
    mapped = sum(1 for j in jamo_list if j != '?')
    unmapped_count = len(unmapped)
    unique_unmapped = list(set(unmapped))

    return {
        'total_phonemes': total,
        'mapped_phonemes': mapped,
        'unmapped_phonemes': unmapped_count,
        'unmapped_list': unique_unmapped,
        'success_rate': (mapped / total * 100) if total > 0 else 0.0
    }


def validate_textgrid_phonemes(textgrid_phonemes: List[str]) -> None:
    """
    Validate that all phonemes from a TextGrid file can be converted.
    Logs warnings for any unmapped phonemes.

    Args:
        textgrid_phonemes (List[str]): Unique phonemes extracted from TextGrid
    """
    stats = get_jamo_statistics(textgrid_phonemes)

    logger.info(f"IPA→Jamo Conversion Statistics:")
    logger.info(f"  Total unique phonemes: {len(set(textgrid_phonemes))}")
    logger.info(f"  Successfully mapped: {stats['mapped_phonemes']}")
    logger.info(f"  Unmapped phonemes: {stats['unmapped_phonemes']}")
    logger.info(f"  Success rate: {stats['success_rate']:.1f}%")

    if stats['unmapped_list']:
        logger.warning(f"Unmapped IPA symbols: {stats['unmapped_list']}")
        logger.warning("Please update IPA_TO_JAMO dictionary with these phonemes")


# ============================================================================
# Module Testing
# ============================================================================

if __name__ == '__main__':
    # Test with actual phonemes found in MFA TextGrid output
    test_phonemes = [
        'c͈', 'd', 'dʑ', 'eː', 'i', 'iː', 'k', 'k̚', 'm', 'n', 'o',
        'pʲ', 'p̚', 'p͈', 'spn', 'tɕ', 'tɕʰ', 't̚', 't͈', 'u', 'w',
        'ŋ', 'ɐ', 'ɛː', 'ɡ', 'ɦ', 'ɨ', 'ɭ', 'ɲ', 'ɸʷ', 'ɾ', 'ɾʲ', 'ʌ', 'ʌː'
    ]

    print("Testing IPA to Jamo Conversion")
    print("=" * 60)

    jamo_list, unmapped = convert_ipa_list_to_jamo(test_phonemes)

    print("\nConversion Results:")
    for ipa, jamo in zip(test_phonemes, jamo_list):
        print(f"  {ipa:5s} → {jamo if jamo else '(empty)'}")

    print("\n" + "=" * 60)
    stats = get_jamo_statistics(test_phonemes)
    print(f"\nStatistics:")
    print(f"  Total phonemes: {stats['total_phonemes']}")
    print(f"  Mapped: {stats['mapped_phonemes']}")
    print(f"  Unmapped: {stats['unmapped_phonemes']}")
    print(f"  Success rate: {stats['success_rate']:.1f}%")

    if stats['unmapped_list']:
        print(f"\nUnmapped phonemes: {stats['unmapped_list']}")
    else:
        print("\n✓ All phonemes successfully mapped!")
